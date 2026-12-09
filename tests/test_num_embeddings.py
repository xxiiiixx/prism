"""T0.3 验收：PLE / PLR / 线性基线。"""

import pytest
import torch

from prism.models.backbones import (
    LinearConEmbedder,
    PLEEmbedder,
    PLREmbedder,
    TabularTransformerEncoder,
    build_con_embedder,
    compute_bins_for_tensor,
)

N_CON = 13
D = 32


def toy_batch(n=64, n_con=N_CON, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, n_con, generator=g)


def test_linear_shape():
    m = LinearConEmbedder(N_CON, D)
    assert m(toy_batch()).shape == (64, N_CON, D)


def test_plr_shape_and_grad():
    m = PLREmbedder(N_CON, D, n_frequencies=8)
    out = m(toy_batch())
    assert out.shape == (64, N_CON, D)
    out.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_plr_inside_encoder():
    # 端到端: PLR 通过 con_embedder 插槽接入表格编码器
    enc = TabularTransformerEncoder(
        n_cat=4, n_con=N_CON, cat_cardinalities=[8, 5, 3, 12],
        d_model=64, num_heads=4, num_layers=2,
        con_embedder=PLREmbedder(N_CON, 64, n_frequencies=8),
    )
    x_cat = torch.randint(0, 3, (4, 4))
    out = enc(x_cat, toy_batch(n=4))
    assert out.shape == (4, 1 + 4 + N_CON, 64)


def test_plr_init_not_overwritten_by_encoder():
    # 编码器的 self.apply(_init_weights) 不能覆盖 rtdl 的专用初始化
    plr = PLREmbedder(N_CON, 64, n_frequencies=8)
    before = plr.impl.linear.weight.detach().clone()
    TabularTransformerEncoder(
        n_cat=4, n_con=N_CON, cat_cardinalities=[8, 5, 3, 12],
        d_model=64, num_heads=4, num_layers=1, con_embedder=plr,
    )
    assert torch.equal(plr.impl.linear.weight, before)


def test_ple_bins_and_shape():
    x = toy_batch(n=256)
    bins = compute_bins_for_tensor(x, n_bins=16)
    assert len(bins) == N_CON
    for b in bins:
        assert b.numel() >= 2
        assert torch.all(b.diff() > 0)
    assert PLEEmbedder(bins, D)(x).shape == (256, N_CON, D)


def test_ple_version_b_and_no_activation_default():
    x = toy_batch(n=64)
    bins = compute_bins_for_tensor(x, n_bins=8)
    m = PLEEmbedder(bins, 8)
    # version="B" 内部有 linear0；activation=False 时没有 ReLU
    assert m.impl.linear0 is not None
    assert m.impl.activation is None
    assert m(x).shape == (64, N_CON, 8)


def test_build_factory():
    assert isinstance(build_con_embedder("linear", N_CON, D), LinearConEmbedder)
    assert isinstance(build_con_embedder("plr", N_CON, D), PLREmbedder)
    bins = compute_bins_for_tensor(toy_batch(n=64), n_bins=8)
    assert isinstance(build_con_embedder("ple", N_CON, D, bins=bins), PLEEmbedder)
    with pytest.raises(ValueError):
        build_con_embedder("nope", N_CON, D)
    with pytest.raises(ValueError):
        build_con_embedder("ple", N_CON, D)


def test_ple_constant_feature():
    # 常数列无法分箱，封装用极窄区间覆盖，不能崩溃
    x = torch.randn(128, 3)
    x[:, 0] = 1.0
    bins = compute_bins_for_tensor(x, n_bins=8)
    assert len(bins) == 3
    assert torch.all(bins[0].diff() > 0)
    assert PLEEmbedder(bins, 8)(x).shape == (128, 3, 8)


def test_bins_are_cpu_regardless_of_input_device():
    # GPU 输入也要生成 CPU bins，避免 PLE 内部跨设备
    x = toy_batch(n=64)
    if torch.cuda.is_available():
        bins = compute_bins_for_tensor(x.cuda(), n_bins=8)
    else:
        bins = compute_bins_for_tensor(x, n_bins=8)
    assert all(b.device.type == "cpu" for b in bins)


def test_bins_reject_nan():
    x = toy_batch(n=64)
    x[0, 0] = float("nan")
    with pytest.raises(ValueError):
        compute_bins_for_tensor(x)
