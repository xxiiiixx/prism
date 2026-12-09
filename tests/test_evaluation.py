"""T1.3 验收：插补评测器。"""

import numpy as np

from prism.evaluation.distribution_metrics import correlation_error, wasserstein_metrics
from prism.evaluation.point_metrics import point_metrics
from prism.evaluation.retrieval_metrics import hit_at_k, precision_at_k, recall_at_k
from prism.evaluation.utility_eval import downstream_utility

N, N_CAT, N_CON = 500, 4, 13
N_FEAT = N_CAT + N_CON


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    truth = np.concatenate([
        rng.integers(0, 5, (N, N_CAT)),
        rng.normal(size=(N, N_CON)),
    ], axis=1).astype(np.float32)
    mask = rng.random((N, N_FEAT)) < 0.3
    return truth, mask


def test_perfect_imputation():
    truth, mask = make_data()
    out = point_metrics(truth, truth, mask, N_CAT)
    assert out["rmse"] == 0.0
    assert out["acc"] == 1.0
    assert out["macro_f1"] == 1.0
    assert wasserstein_metrics(truth, truth, mask, N_CAT)["wd_mean"] == 0.0
    assert correlation_error(truth, truth, N_CAT)["corr_frobenius"] == 0.0


def test_category_accuracy_counts_masked_cells():
    # 一列 100 个位置全对，另一列 50 个缺失位置全错。
    n = 100
    truth = np.zeros((n, 3), dtype=np.float32)
    truth[:, 0] = np.arange(n) % 4
    truth[:, 1] = np.arange(n) % 11
    truth[:, 2] = 0.0
    imputed = truth.copy()
    imputed[:, 1] = (truth[:, 1] + 1) % 11
    mask = np.ones_like(truth, dtype=bool)
    mask[:50, 1] = False
    out = point_metrics(imputed, truth, mask, n_cat=2)
    assert np.isclose(out["acc"], 100 / 150)
    assert np.isclose(out["macro_f1"], 0.5)


def test_category_rounding_uses_rint():
    truth = np.array([[2.0, 0.0]], dtype=np.float32)
    imputed = np.array([[1.98, 0.0]], dtype=np.float32)
    mask = np.ones_like(truth, dtype=bool)
    out = point_metrics(imputed, truth, mask, n_cat=1)
    assert out["acc"] == 1.0


def test_single_continuous_column_does_not_crash():
    truth = np.random.default_rng(0).normal(size=(50, 1)).astype(np.float32)
    mask = np.ones_like(truth, dtype=bool)
    assert correlation_error(truth, truth, n_cat=0)["corr_frobenius"] >= 0.0


def test_physical_scale_per_column():
    truth, mask = make_data()
    imputed = truth.copy()
    imputed[:, N_CAT:] += 1.0
    out = point_metrics(imputed, truth, mask, N_CAT,
                        con_std=np.full(N_CON, 2.0))
    for stats in out["physical_per_col"].values():
        assert np.isclose(stats["rmse"], 2.0)


def test_metrics_only_use_masked_positions():
    truth, mask = make_data()
    a = truth.copy()
    b = truth.copy()
    b[~mask] = 999.0
    assert point_metrics(a, truth, mask, N_CAT) == point_metrics(b, truth, mask, N_CAT)


def test_utility_with_categorical_features():
    truth, _ = make_data()
    labels = truth[:, 0].astype(np.int64) % 3
    out = downstream_utility(
        truth, labels, train_idx=list(range(400)), test_idx=list(range(400, 500)),
        n_cat=N_CAT, max_iter=30, max_classes=3,
    )
    assert out["acc"] > 0.8


def test_deterministic():
    truth, mask = make_data()
    imputed = truth.copy()
    imputed[:, N_CAT:] += 0.5
    assert point_metrics(imputed, truth, mask, N_CAT) == point_metrics(imputed, truth, mask, N_CAT)


def test_retrieval_metrics():
    assert recall_at_k([1, 2, 3], [2, 3], 3) == 1.0
    assert precision_at_k([1, 2, 3], [2, 3], 3) == 2 / 3
    assert hit_at_k([1, 2, 3], [3, 4], 2) == 0.0
    assert hit_at_k([1, 2, 3], [3, 4], 3) == 1.0
