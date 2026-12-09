"""检索指标（T3.3 用）。"""

from __future__ import annotations

from typing import Iterable


def recall_at_k(retrieved: Iterable[int], relevant: Iterable[int], k: int) -> float:
    """前 k 个里命中的相关样本 / 全部相关样本。"""
    top = list(retrieved)[:k]
    rel = set(relevant)
    if not rel:
        return float("nan")
    return len(set(top) & rel) / len(rel)


def precision_at_k(retrieved: Iterable[int], relevant: Iterable[int], k: int) -> float:
    """前 k 个里命中的相关样本 / k。"""
    top = list(retrieved)[:k]
    if not top:
        return float("nan")
    return len(set(top) & set(relevant)) / len(top)


def hit_at_k(retrieved: Iterable[int], relevant: Iterable[int], k: int) -> float:
    """前 k 个里是否至少命中一个相关样本。"""
    top = list(retrieved)[:k]
    return float(len(set(top) & set(relevant)) > 0)
