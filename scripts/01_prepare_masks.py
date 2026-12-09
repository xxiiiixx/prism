#!/usr/bin/env python
"""为 val/test 预生成固定缺失掩码，锁定所有基线 / 消融的测试位置。

输出: /backup01/caiwang/prism/data/dvm/masks/{split}_{mech}_{rate}.pt
格式: bool Tensor[N, 17]，True = 缺失

整列机制（rfm/mifm/lifm）的列选择跨 split 共享；mifm/lifm 的重要性排序在训练集上算一次。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prism.data.masking import (  # noqa: E402
    ensure_observed, importance_order, lifm_mask, mar_mask, mcar_mask,
    mifm_mask, mnar_mask, rfm_mask,
)

MECHS = ["mcar", "mar", "mnar", "rfm", "mifm", "lifm"]
RATES = [0.1, 0.3, 0.5, 0.7, 0.9]
SPLITS = ["val", "test"]
COLUMN_MECHS = {"rfm", "mifm", "lifm"}


def seed_of(split: str, mech: str, rate: float) -> int:
    # 整列机制的列选择与 split 无关，三个 split 缺同一批列
    key = f"{mech}_{rate}" if mech in COLUMN_MECHS else f"{split}_{mech}_{rate}"
    return zlib.crc32(key.encode()) % (2**32)


def make_mask(x: np.ndarray, y: np.ndarray, mech: str, rate: float,
              rng: np.random.Generator, importance: np.ndarray) -> np.ndarray:
    if mech == "mcar":
        mask = mcar_mask(x, rate, rng)
    elif mech == "mar":
        mask = mar_mask(x, rate, rng)
    elif mech == "mnar":
        mask = mnar_mask(x, rate, rng)
    elif mech == "rfm":
        mask = rfm_mask(x, rate, rng)
    elif mech == "mifm":
        mask = mifm_mask(x, y, rate, rng, importance=importance)
    elif mech == "lifm":
        mask = lifm_mask(x, y, rate, rng, importance=importance)
    else:
        raise ValueError(f"未知机制: {mech}")
    return ensure_observed(mask, rng)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/backup01/caiwang/prism/data/dvm"))
    parser.add_argument("--out", type=Path, default=Path("/backup01/caiwang/prism/data/dvm/masks"))
    args = parser.parse_args()

    meta = pd.read_json(args.data / "meta.json", typ="series")
    cols = list(meta["cat_cols"]) + list(meta["con_cols"])

    # 清理旧文件，避免残留已废弃的机制
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    # 重要性排序只在训练集上算一次，val/test 复用
    train_df = pd.read_csv(args.data / "train.csv")
    imp = importance_order(
        train_df[cols].to_numpy(dtype=np.float32),
        train_df["label"].to_numpy(dtype=np.int64),
    )
    print("importance order:", imp.tolist())

    for split in SPLITS:
        df = pd.read_csv(args.data / f"{split}.csv")
        x = df[cols].to_numpy(dtype=np.float32)
        y = df["label"].to_numpy(dtype=np.int64)
        for mech in MECHS:
            for rate in RATES:
                rng = np.random.default_rng(seed_of(split, mech, rate))
                mask = make_mask(x, y, mech, rate, rng, imp)
                torch.save(torch.from_numpy(mask), args.out / f"{split}_{mech}_{rate}.pt")
                print(f"{split:4s} {mech:4s} rate={rate:.1f} "
                      f"actual={mask.mean():.4f} empty_rows={int(mask.all(axis=1).sum())}")


if __name__ == "__main__":
    main()
