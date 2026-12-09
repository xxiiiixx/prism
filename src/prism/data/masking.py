"""缺失掩码生成器（MCAR/MAR/MNAR/RFM/MIFM/LIFM）。

输入: x (N, n_features) 或 (B, n_features)
输出: bool 掩码，True = 缺失

约定:
- 单元格级机制（MCAR/MAR/MNAR）接受 np.random.Generator，同种子可复现；
- MAR 的参考列始终保持观测，缺失概率由该列的 |z| 决定；
- MNAR 取每列的双侧极端值（|x - mean| 最大的 rate 比例）；
- 整列机制（RFM/MIFM/LIFM）的列选择与 split 无关；MIFM/LIFM 的 importance
  必须在训练集上算好再传入，避免在测试集上重新拟合造成泄漏；
- ensure_observed 返回副本，不修改入参；传入 native_mask 时不会动原生缺失位置。
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def mcar_mask(x: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """完全随机缺失：每个单元格独立抛硬币。"""
    return rng.random(x.shape) < rate


# 官方 TIP 把 MCAR 叫 RVM
rvm_mask = mcar_mask


def mar_mask(x: np.ndarray, rate: float, rng: np.random.Generator,
             depend_col: Optional[int] = None) -> np.ndarray:
    """随机缺失：参考列保持观测，其余列的缺失概率随参考列 |z| 增大。

    用 z_i * u_ij 排序取 Top-k，既保证缺失率精确等于 rate，又让高 z 行更容易缺。
    """
    n, m = x.shape
    d = m - 1 if depend_col is None else depend_col
    z = np.abs((x[:, d] - x[:, d].mean()) / (x[:, d].std() + 1e-8))
    score = z[:, None] * rng.random((n, m))
    score[:, d] = -np.inf
    k = min(int(round(rate * n * m)), n * (m - 1))
    mask = np.zeros((n, m), dtype=bool)
    if k > 0:
        flat = score.ravel()
        mask.ravel()[np.argpartition(flat, -k)[-k:]] = True
    mask[:, d] = False
    return mask


def mnar_mask(x: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """信息性缺失：每列按 |x - mean| 取双侧极端值。"""
    n, m = x.shape
    mask = np.zeros((n, m), dtype=bool)
    k = int(round(rate * n))
    if k == 0:
        return mask
    for j in range(m):
        score = np.abs(x[:, j] - x[:, j].mean())
        mask[np.argpartition(score, -k)[-k:], j] = True
    return mask


def rfm_mask(x: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """随机整列缺失。"""
    n, m = x.shape
    mask = np.zeros((n, m), dtype=bool)
    k = int(round(rate * m))
    if k == 0:
        return mask
    cols = rng.choice(m, size=min(k, m), replace=False)
    mask[:, cols] = True
    return mask


def importance_order(x: np.ndarray, y: np.ndarray,
                     n_estimators: int = 100,
                     max_depth: Optional[int] = None,
                     random_state: int = 2022) -> np.ndarray:
    """在训练集上拟合随机森林，返回特征重要性从高到低的索引。"""
    from sklearn.ensemble import RandomForestClassifier

    forest = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        n_jobs=-1, random_state=random_state,
    )
    forest.fit(x, y)
    return np.argsort(forest.feature_importances_)[::-1]


def _column_mask(x: np.ndarray, k: int, cols: np.ndarray) -> np.ndarray:
    mask = np.zeros(x.shape, dtype=bool)
    if k > 0:
        mask[:, cols[:k]] = True
    return mask


def mifm_mask(x: np.ndarray, y: Optional[np.ndarray], rate: float,
              rng: Optional[np.random.Generator] = None,
              importance: Optional[np.ndarray] = None,
              n_estimators: int = 100,
              max_depth: Optional[int] = None) -> np.ndarray:
    """按重要性，整列缺失最重要的列。

    评测时必须传训练集算好的 importance；否则会在当前数据上重新拟合。
    """
    if importance is None and y is None:
        raise ValueError("importance=None 时必须提供 y（在训练集上拟合）")
    order = importance if importance is not None else importance_order(x, y, n_estimators, max_depth)
    k = int(round(rate * x.shape[1]))
    return _column_mask(x, k, order)


def lifm_mask(x: np.ndarray, y: Optional[np.ndarray], rate: float,
              rng: Optional[np.random.Generator] = None,
              importance: Optional[np.ndarray] = None,
              n_estimators: int = 100,
              max_depth: Optional[int] = None) -> np.ndarray:
    """按重要性，整列缺失最不重要的列。"""
    if importance is None and y is None:
        raise ValueError("importance=None 时必须提供 y（在训练集上拟合）")
    order = importance if importance is not None else importance_order(x, y, n_estimators, max_depth)
    k = int(round(rate * x.shape[1]))
    return _column_mask(x, k, order[::-1])


def remask(native_mask: np.ndarray, rate: float,
           rng: np.random.Generator) -> np.ndarray:
    """在已观测位置上叠加人工掩码，原生缺失保持不变。"""
    observed = ~native_mask
    holes = rng.random(native_mask.shape) < rate
    return native_mask | (observed & holes)


def ensure_observed(mask: np.ndarray, rng: np.random.Generator,
                    native_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """返回副本，并保证每行至少一个可见列。

    native_mask 用于保护原生缺失：只在非原生缺失的位置里挑一列恢复；
    原生整行缺失的行无法恢复，原样保留。
    """
    out = mask.copy()
    empty = out.all(axis=1)
    if not empty.any():
        return out

    allowed = None if native_mask is None else ~native_mask
    for row in np.where(empty)[0]:
        candidates = np.arange(out.shape[1]) if allowed is None else np.where(allowed[row])[0]
        if len(candidates):
            out[row, rng.choice(candidates)] = False
    return out


class DynamicMasker:
    """训练期动态混合掩码：ρ ~ U[rho_min, rho_max]，随机切 RVM / RFM。"""

    def __init__(self, rho_min: float = 0.15, rho_max: float = 0.85,
                 p_rfm: float = 0.5, seed: Optional[int] = None) -> None:
        self.rho_min = rho_min
        self.rho_max = rho_max
        self.p_rfm = p_rfm
        self.rng = np.random.default_rng(seed)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # 支持 (N, D) 或单条 (D,)
        squeeze = x.ndim == 1
        arr = x[None, :] if squeeze else x
        rho = float(self.rng.uniform(self.rho_min, self.rho_max))
        if self.rng.random() < self.p_rfm:
            mask = rfm_mask(arr, rho, self.rng)
        else:
            mask = mcar_mask(arr, rho, self.rng)
        mask = ensure_observed(mask, self.rng)
        return mask[0] if squeeze else mask
