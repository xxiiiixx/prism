"""下游效用：用插补后的表训练分类器，在测试集上评估。"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


def downstream_utility(imputed: np.ndarray, labels: np.ndarray,
                       train_idx: Sequence[int], test_idx: Sequence[int],
                       n_cat: int = 0, max_iter: int = 100,
                       random_state: int = 0,
                       max_classes: Optional[int] = None) -> dict:
    """插补表 -> 梯度提升分类 -> Acc / AUC。

    n_cat > 0 时前 n_cat 列作为类别特征（四舍五入后传入 categorical_features）。
    max_classes 只按训练集标签分布选择，避免窥探测试集。
    """
    X = np.asarray(imputed, dtype=np.float64).copy()
    y = np.asarray(labels, dtype=np.int64)

    if n_cat > 0:
        X[:, :n_cat] = np.rint(X[:, :n_cat])

    if max_classes is not None:
        # 只看训练集标签分布
        counts = np.bincount(y[train_idx])
        keep = np.argsort(counts)[::-1][:max_classes]
        keep_mask = np.isin(y, keep)
        position = {int(o): i for i, o in enumerate(np.where(keep_mask)[0])}
        X, y = X[keep_mask], y[keep_mask]
        remap = {int(c): i for i, c in enumerate(sorted(keep.tolist()))}
        y = np.array([remap[int(v)] for v in y], dtype=np.int64)
        train_idx = [position[i] for i in train_idx if i in position]
        test_idx = [position[i] for i in test_idx if i in position]
        if not train_idx or not test_idx:
            return {"acc": float("nan"), "auc": float("nan")}

    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        random_state=random_state,
        categorical_features=list(range(n_cat)) if n_cat > 0 else None,
    )
    clf.fit(X[train_idx], y[train_idx])
    pred = clf.predict(X[test_idx])
    proba = clf.predict_proba(X[test_idx])

    acc = float(accuracy_score(y[test_idx], pred))
    try:
        if len(np.unique(y)) == 2:
            auc = float(roc_auc_score(y[test_idx], proba[:, 1]))
        else:
            auc = float(roc_auc_score(y[test_idx], proba, multi_class="ovr"))
    except ValueError:
        auc = float("nan")
    return {"acc": acc, "auc": auc}
