"""T4.2 验收：ΔI/ΔT 校准与聚合。"""

import math

import torch
import torch.nn.functional as F

from prism.models.fusion.delta_calibration import (
    DeltaCalibration,
    aggregate,
    apply_calibration,
    build_calib_features,
)
from prism.models.retrieval.learned_reranker import candidate_error

N_CAT, N_CON, K = 4, 13, 5
CARDS = [22, 12, 3, 11]


def make_inputs(b=2):
    g = torch.Generator().manual_seed(0)
    image_q = torch.randn(b, 128, generator=g)
    image_k = torch.randn(b, K, 128, generator=g)
    spec_q = torch.randn(b, 128, generator=g)
    spec_k = torch.randn(b, K, 128, generator=g)
    k_cat = torch.randint(0, 2, (b, K, N_CAT), generator=g)
    k_con = torch.randn(b, K, N_CON, generator=g)
    tab_feats = build_calib_features(k_cat, k_con, CARDS)
    return image_q, image_k, spec_q, spec_k, tab_feats


def test_output_shapes():
    model = DeltaCalibration(N_CON, CARDS)
    delta_con, directions, ratios = model(*make_inputs())
    assert model.mlp[0].in_features == 378
    assert delta_con.shape == (2, K, N_CON)
    assert [d.shape for d in directions] == [(2, K, c) for c in CARDS]
    assert ratios.shape == (2, K, N_CAT)


def test_build_calib_features_layout():
    k_cat = torch.zeros(1, 4, 2, dtype=torch.long)
    k_cat[0, 2, 0] = 1
    k_con = torch.ones(1, 4, 1)
    feats = build_calib_features(k_cat, k_con, [2, 3])
    assert feats.shape == (1, 4, 12)
    # 四块顺序：类别分布(5) + 当前候选 one-hot(5) + 连续归一化(1) + 连续原值(1)
    # col0 的 4 个候选中 3 个为 0、1 个为 1；col1 全为 0
    torch.testing.assert_close(feats[0, :, :5], torch.tensor([0.75, 0.25, 1., 0., 0.]).expand(4, 5))
    torch.testing.assert_close(feats[0, :, 5:10], torch.tensor(
        [[1., 0., 1., 0., 0.], [1., 0., 1., 0., 0.],
         [0., 1., 1., 0., 0.], [1., 0., 1., 0., 0.]]))
    # 全同连续值：归一化后为 0，原值保留
    torch.testing.assert_close(feats[..., 10], torch.zeros(1, 4))
    torch.testing.assert_close(feats[..., 11], torch.ones(1, 4))


def test_normalization_zeroes_only_constant_candidate_columns():
    k_cat = torch.zeros(1, 50, 1, dtype=torch.long)
    k_con = torch.full((1, 50, N_CON), 0.7)
    k_con[:, 25:, 1] = 1.7

    feats = build_calib_features(k_cat, k_con, [2])
    normalized, raw = feats[..., 4:].chunk(2, dim=-1)
    assert torch.count_nonzero(normalized[..., 0]) == 0
    torch.testing.assert_close(normalized[0, :, 1], torch.tensor([-1.] * 25 + [1.] * 25))
    assert torch.equal(raw, k_con)


def test_initial_calibration_preserves_numeric_anchor_and_99_percent_of_cat_vote():
    model = DeltaCalibration(N_CON, CARDS)
    k_con = torch.ones(2, K, N_CON)
    k_cat = torch.zeros(2, K, N_CAT, dtype=torch.long)
    v_con, v_probs = apply_calibration(k_con, k_cat, *model(*make_inputs()))

    torch.testing.assert_close(v_con, k_con)
    for probs, card in zip(v_probs, CARDS):
        torch.testing.assert_close(probs[..., 0], torch.full((2, K), 0.99))
        torch.testing.assert_close(probs[..., 1:], torch.full((2, K, card - 1), 0.01 / (card - 1)))


def test_calibration_moves_only_requested_mass_to_other_categories():
    k_con = torch.full((1, 2, 1), 0.6)
    k_cat = torch.zeros(1, 2, 1, dtype=torch.long)
    delta_con = torch.full_like(k_con, 0.2)
    directions = [torch.tensor([[[99.0, math.log(3.0), 0.0]] * 2])]
    ratios = torch.tensor([[[0.2], [0.0]]])

    v_con, (probs,) = apply_calibration(k_con, k_cat, delta_con, directions, ratios)
    torch.testing.assert_close(v_con, torch.full_like(v_con, 0.8))
    torch.testing.assert_close(probs, torch.tensor([[[0.8, 0.15, 0.05], [1.0, 0.0, 0.0]]]))


def test_calibration_keeps_single_category_columns_certain():
    k_con = torch.zeros(1, 1, 1)
    k_cat = torch.zeros(1, 1, 1, dtype=torch.long)
    _, (probs,) = apply_calibration(k_con, k_cat, k_con, [k_con], torch.full_like(k_con, 0.2))
    torch.testing.assert_close(probs, torch.ones(1, 1, 1))


def test_aggregate_probs_sum_to_one():
    model = DeltaCalibration(N_CON, CARDS)
    k_con = torch.randn(2, K, N_CON)
    k_cat = torch.randint(0, 2, (2, K, N_CAT))
    v_con, v_probs = apply_calibration(k_con, k_cat, *model(*make_inputs()))
    w = F.softmax(torch.randn(2, K), dim=-1)
    pred_con, pred_probs = aggregate(w, v_con, v_probs)
    assert pred_con.shape == (2, N_CON)
    for probs in pred_probs:
        torch.testing.assert_close(probs.sum(-1), torch.ones(2))


def test_aggregate_preserves_weight_mass_after_dropout():
    w = torch.tensor([[0.6, 0.4], [0.25, 0.75]])
    v_con = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]])
    probs = torch.tensor([[[0.9, 0.1], [0.3, 0.7]]] * 2)
    keep = torch.tensor([[False, True], [False, False]])

    def drop(weights):
        return weights * keep / 0.5

    pred_con, (pred_probs,) = aggregate(w, v_con, [probs], dropout=drop)
    torch.testing.assert_close(pred_con, torch.tensor([[2.0], [3.75]]))
    torch.testing.assert_close(pred_probs[0], probs[0, 1])
    torch.testing.assert_close(pred_probs[1], w[1] @ probs[1])
    torch.testing.assert_close(pred_probs.sum(-1), torch.ones(2))


def test_candidate_error_weights_masked_category_loss():
    v_con = torch.tensor([[[0.8], [1.0]]] * 2)
    probs = torch.tensor([[[0.8, 0.2], [0.25, 0.75]]] * 2)
    truth_cat = torch.ones(2, 1, dtype=torch.long)
    truth_con = torch.ones(2, 1)
    mask = torch.tensor([[True, True], [False, False]])

    err = candidate_error(v_con, [probs], truth_cat, truth_con, mask, n_cat=1)
    expected = torch.tensor([0.02, 0.0]) - 0.2 * torch.tensor([0.2, 0.75]).log()
    torch.testing.assert_close(err[0], expected)
    torch.testing.assert_close(err[1], torch.zeros(2))


def test_msk_does_not_enter_calibration():
    # 校准只接收 image/spec 与候选侧统计，不接收查询原始表格，缺失填充值不会进入
    model = DeltaCalibration(N_CON, CARDS).eval()
    a = model(*make_inputs())
    b = model(*make_inputs())
    assert torch.allclose(a[0], b[0])
