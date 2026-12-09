"""分布保真度指标：1-Wasserstein 与相关矩阵误差。"""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def wasserstein_metrics(imputed: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                        n_cat: int) -> dict:
    """每列在缺失位置的 1-Wasserstein 距离；类别列跳过。"""
    imputed = np.asarray(imputed, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    per_col = {}
    values = []
    for j in range(n_cat, truth.shape[1]):
        m = mask[:, j]
        if not m.any():
            continue
        d = float(wasserstein_distance(truth[m, j], imputed[m, j]))
        per_col[int(j)] = d
        values.append(d)
    return {
        "wd_per_col": per_col,
        "wd_mean": float(np.mean(values)) if values else float("nan"),
    }


def correlation_error(imputed: np.ndarray, truth: np.ndarray,
                      n_cat: int) -> dict:
    """完整插补表与真值表的列间相关矩阵 Frobenius 误差。"""
    imputed = np.asarray(imputed, dtype=np.float64)[:, n_cat:]
    truth = np.asarray(truth, dtype=np.float64)[:, n_cat:]

    def corr(x):
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.corrcoef(x, rowvar=False)
        # 单列时 corrcoef 返回 0 维标量，先升成矩阵再算范数
        return np.atleast_2d(np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0))

    return {"corr_frobenius": float(np.linalg.norm(corr(imputed) - corr(truth), ord="fro"))}
