"""T4.1 验收：精排严格屏蔽 [MSK] 位置。"""

import torch

from prism.models.retrieval.coarse_reranker import coarse_score
from prism.models.retrieval.learned_reranker import build_features

N_CAT, N_CON = 4, 13
CARDS = [22, 12, 3, 11]
D = 8


def make_batch(b=2, k=10):
    g = torch.Generator().manual_seed(0)
    q_tab = torch.randn(b, N_CAT + N_CON, generator=g)
    k_tab = torch.randn(b, k, N_CAT + N_CON, generator=g)
    q_mask = torch.zeros(b, N_CAT + N_CON, dtype=torch.bool)
    k_mask = torch.zeros(b, k, N_CAT + N_CON, dtype=torch.bool)
    return q_tab, k_tab, q_mask, k_mask


def _fine(q_tab, k_tab, q_mask, k_mask):
    b, k, _ = k_tab.shape
    g = torch.Generator().manual_seed(1)
    q_spec = torch.randn(b, D, generator=g)
    q_img = torch.randn(b, D, generator=g)
    k_spec = torch.randn(b, k, D, generator=g)
    k_img = torch.randn(b, k, D, generator=g)
    alpha = 1.0 - q_mask.float().mean(dim=1)
    coarse_raw = coarse_score(q_spec, q_img, k_spec, k_img, alpha)
    feats = build_features(q_spec, q_img, q_tab, q_mask,
                           k_spec, k_img, k_tab, k_mask, alpha, coarse_raw,
                           cat_cards=CARDS, n_cat=N_CAT)
    return feats[..., 3]


def test_msk_value_does_not_affect_fine():
    q_tab, k_tab, q_mask, k_mask = make_batch()
    q_mask[:, [0, 4]] = True
    a = q_tab.clone()
    b = q_tab.clone()
    b[:, [0, 4]] = 99999.0
    assert torch.allclose(_fine(a, k_tab, q_mask, k_mask),
                          _fine(b, k_tab, q_mask, k_mask))


def test_fine_identical_rows_is_zero():
    q_tab, k_tab, q_mask, k_mask = make_batch(b=1, k=3)
    k_tab[:, 0] = q_tab
    assert torch.isclose(_fine(q_tab, k_tab, q_mask, k_mask)[0, 0],
                         torch.tensor(0.0))


def test_coarse_alpha_one_uses_only_spec():
    q_spec = torch.randn(2, 8)
    q_img = torch.randn(2, 8)
    k_spec = torch.randn(2, 5, 8)
    k_img = torch.randn(2, 5, 8)
    out = coarse_score(q_spec, q_img, k_spec, k_img, torch.ones(2))
    expect = torch.einsum("bd,bkd->bk", q_spec, k_spec)
    assert torch.allclose(out, expect)
