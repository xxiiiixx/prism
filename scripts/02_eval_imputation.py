#!/usr/bin/env python
"""用固定掩码评测插补结果（T1.3 自测：perfect vs mean）。

用法:
    .venv/bin/python scripts/02_eval_imputation.py --split val --mech mcar --rate 0.3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prism.evaluation.distribution_metrics import correlation_error, wasserstein_metrics  # noqa: E402
from prism.evaluation.point_metrics import point_metrics  # noqa: E402
from prism.evaluation.utility_eval import downstream_utility  # noqa: E402


def make_imputations(truth: np.ndarray, mask: np.ndarray, n_cat: int) -> dict:
    # 完美插补
    perfect = truth.copy()

    # 均值/众数插补：只用已观测位置
    mean_imp = truth.copy()
    for j in range(truth.shape[1]):
        observed = ~mask[:, j]
        if not observed.any():
            continue
        if j < n_cat:
            vals, counts = np.unique(truth[observed, j], return_counts=True)
            fill = vals[np.argmax(counts)]
        else:
            fill = truth[observed, j].mean()
        mean_imp[mask[:, j], j] = fill
    return {"perfect": perfect, "mean": mean_imp}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/backup01/caiwang/prism/data/dvm"))
    parser.add_argument("--out", type=Path, default=Path("/backup01/caiwang/prism/runs/eval"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--mech", default="mcar")
    parser.add_argument("--rate", type=float, default=0.3)
    args = parser.parse_args()

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    cols = meta["cat_cols"] + meta["con_cols"]
    n_cat = len(meta["cat_cols"])

    df = pd.read_csv(args.data / f"{args.split}.csv")
    truth = df[cols].to_numpy(dtype=np.float32)
    mask = torch.load(args.data / "masks" / f"{args.split}_{args.mech}_{args.rate}.pt").numpy()
    labels = df["label"].to_numpy(dtype=np.int64)

    n = len(df)
    train_idx = list(range(int(n * 0.8)))
    test_idx = list(range(int(n * 0.8), n))

    from datetime import datetime
    run_dir = args.out / f"{args.split}_{args.mech}_{args.rate}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, imputed in make_imputations(truth, mask, n_cat).items():
        # 未缺失位置统一用真值，避免插补器在这些位置引入偏差
        imputed = np.where(mask, imputed, truth)
        result = {
            "split": args.split, "mech": args.mech, "rate": args.rate, "method": name,
            **point_metrics(imputed, truth, mask, n_cat,
                            con_mean=meta["con_mean"], con_std=meta["con_std"]),
            **wasserstein_metrics(imputed, truth, mask, n_cat),
            **correlation_error(imputed, truth, n_cat),
            "utility": downstream_utility(imputed, labels, train_idx, test_idx,
                                          n_cat=n_cat, max_iter=50, max_classes=20),
        }
        # WD 的逐列字典太大，汇总里只留均值
        result.pop("wd_per_col", None)
        rows.append(result)
        print(json.dumps(result, ensure_ascii=False))

    out_path = run_dir / "results.json"
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
