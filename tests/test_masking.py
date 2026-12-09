"""T1.2 验收：六种缺失掩码。"""

import numpy as np
import pytest

from prism.data.masking import (
    DynamicMasker, ensure_observed, importance_order, lifm_mask, mar_mask,
    mcar_mask, mifm_mask, mnar_mask, remask, rfm_mask, rvm_mask,
)

N, M = 2000, 17


def data(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N, M)).astype(np.float32)
    y = rng.integers(0, 3, size=N)
    return x, y


@pytest.mark.parametrize("fn", [mcar_mask, rvm_mask, mar_mask, mnar_mask])
def test_cell_level_rate(fn):
    x, _ = data()
    mask = fn(x, 0.3, np.random.default_rng(0))
    assert mask.shape == x.shape
    assert abs(mask.mean() - 0.3) < 0.03


def test_mar_keeps_reference_column():
    # 参考列必须保持观测，且不能整行全删
    x, _ = data()
    mask = mar_mask(x, 0.5, np.random.default_rng(0), depend_col=3)
    assert mask[:, 3].sum() == 0
    assert mask.all(axis=1).sum() < N * 0.01


def test_mnar_covers_both_tails():
    # MNAR 取双侧极端值，不是只删最大值
    x, _ = data()
    mask = mnar_mask(x, 0.3, np.random.default_rng(0))
    missing = x[mask[:, 0], 0]
    assert missing.max() > x[:, 0].mean()
    assert missing.min() < x[:, 0].mean()


def test_column_level_is_whole_columns():
    x, y = data()
    imp = importance_order(x, y, n_estimators=10)
    for mask in (
        rfm_mask(x, 0.3, np.random.default_rng(0)),
        mifm_mask(x, y, 0.3, importance=imp),
        lifm_mask(x, y, 0.3, importance=imp),
    ):
        ratio = mask.mean(axis=0)
        assert np.all((ratio == 0) | (ratio == 1))
        assert 0 < ratio.sum() < M


def test_mifm_lifm_shared_columns_across_splits():
    x, y = data()
    imp = importance_order(x, y, n_estimators=10)
    a = mifm_mask(x[:500], y[:500], 0.3, importance=imp)
    b = mifm_mask(x[500:], y[500:], 0.3, importance=imp)
    assert np.array_equal(a[0], b[0])

    a = lifm_mask(x[:500], y[:500], 0.3, importance=imp)
    b = lifm_mask(x[500:], y[500:], 0.3, importance=imp)
    assert np.array_equal(a[0], b[0])


def test_mifm_requires_y_or_importance():
    x, _ = data()
    with pytest.raises(ValueError):
        mifm_mask(x, None, 0.3)
    with pytest.raises(ValueError):
        lifm_mask(x, None, 0.3)


def test_rate_zero_returns_empty_mask():
    x, y = data()
    assert not mcar_mask(x, 0.0, np.random.default_rng(0)).any()
    assert not mnar_mask(x, 0.0, np.random.default_rng(0)).any()
    assert not rfm_mask(x, 0.0, np.random.default_rng(0)).any()
    assert not mifm_mask(x, y, 0.0, importance=np.arange(M)).any()


def test_remask_keeps_native_missing():
    rng = np.random.default_rng(0)
    native = rng.random((N, M)) < 0.2
    mask = remask(native, 0.5, rng)
    assert np.all(mask[native])
    assert mask.mean() > native.mean()


def test_ensure_observed_returns_copy_and_protects_native():
    rng = np.random.default_rng(0)
    mask = np.ones((10, 5), dtype=bool)
    original = mask.copy()
    out = ensure_observed(mask, rng)
    assert np.array_equal(mask, original)   # 入参不被修改
    assert not out.all(axis=1).any()

    # 原生整行缺失无法恢复，保持原样
    native = np.ones((10, 5), dtype=bool)
    out = ensure_observed(native.copy(), rng, native_mask=native)
    assert out.all(axis=1).all()


def test_dynamic_masker_rate_in_range():
    x, _ = data()
    masker = DynamicMasker(seed=0)
    rates = [masker(x).mean() for _ in range(20)]
    assert all(0.1 <= r <= 0.9 for r in rates)
