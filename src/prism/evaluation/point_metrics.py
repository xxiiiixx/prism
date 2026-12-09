"""点估计指标：连续 RMSE/MAE、类别 Accuracy/Macro-F1。

约定:
- imputed / truth 形状 (N, n_features)，前 n_cat 列是类别（整数 code），其余连续；
- mask (N, n_features)，True = 缺失；指标只在 mask=True 位置计算；
- 类别 Accuracy 按缺失位置等权，Macro-F1 逐列计算再平均，避免标签碰撞；
- 类别预测用 np.rint 四舍五入，兼容浮点输出。
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import f1_score


def point_metrics(imputed: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                  n_cat: int, con_mean: Optional[np.ndarray] = None,
                  con_std: Optional[np.ndarray] = None) -> dict:
    imputed = np.asarray(imputed, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    # 连续列：标准化尺度
    con_mask = mask[:, n_cat:]
    diff = imputed[:, n_cat:] - truth[:, n_cat:]
    if con_mask.any():
        out = {
            "rmse": float(np.sqrt(np.mean(diff[con_mask] ** 2))),
            "mae": float(np.mean(np.abs(diff[con_mask]))),
        }
    else:
        out = {"rmse": float("nan"), "mae": float("nan")}

    # 逐列物理尺度：避免被大尺度列（价格）主导
    if con_std is not None:
        con_std = np.asarray(con_std, dtype=np.float64)
        per_col = {}
        for j in range(n_cat, truth.shape[1]):
            m = mask[:, j]
            if not m.any():
                continue
            err = (diff[:, j - n_cat][m]) * con_std[j - n_cat]
            per_col[int(j)] = {
                "rmse": float(np.sqrt(np.mean(err ** 2))),
                "mae": float(np.mean(np.abs(err))),
            }
        out["physical_per_col"] = per_col

    cat_correct = 0
    cat_count = 0
    f1s = []
    for j in range(n_cat):
        m = mask[:, j]
        if not m.any():
            continue
        y_pred = np.rint(imputed[:, j][m]).astype(np.int64)
        y_true = truth[:, j][m].astype(np.int64)
        cat_correct += np.count_nonzero(y_true == y_pred)
        cat_count += y_true.size
        f1s.append(float(f1_score(y_true, y_pred, average="macro", zero_division=0)))
    out["acc"] = cat_correct / cat_count if cat_count else float("nan")
    out["macro_f1"] = float(np.mean(f1s)) if f1s else float("nan")
    return out
