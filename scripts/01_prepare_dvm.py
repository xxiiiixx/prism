#!/usr/bin/env python
"""复刻官方 DVM 预处理（一图一表），产物写到 /backup01/caiwang/prism/data/dvm。

步骤:
  1. 读 tables_V2.0 的四张表
  2. Image_table 按 Adv_ID 去重，一图一表
  3. Ad_table + Price_table + Image_table 合并
  4. 清洗：dropna、Engine_size 提数值
  5. 物理 4 列从 Ad_table (extra).csv 重跑填充 + ±50 抖动
  6. 类别编码、连续 13 列
  7. 过滤车型样本 <100，Genmodel_ID 重映射
  8. 按 Genmodel_ID 分层 40/10/50（random_state=2022）
  9. 标准化统计只在训练集拟合
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

CON_COLS = [
    "Adv_year", "Adv_month", "Reg_year", "Runned_Miles", "Price",
    "Seat_num", "Door_num", "Entry_price", "Engine_size",
]
PHYS_COLS = ["Wheelbase", "Height", "Width", "Length"]
CAT_COLS = ["Color", "Bodytype", "Gearbox", "Fuel_type"]
CON_ALL = CON_COLS + PHYS_COLS


def read_tables(tables: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ad = pd.read_csv(tables / "Ad_table.csv", low_memory=False)
    ad.rename(columns={" Genmodel": "Genmodel", " Genmodel_ID": "Genmodel_ID"}, inplace=True)

    price = pd.read_csv(tables / "Price_table.csv")
    price.rename(columns={" Genmodel": "Genmodel", " Genmodel_ID": "Genmodel_ID",
                          " Year": "Year", " Entry_price": "Entry_price"}, inplace=True)

    image = pd.read_csv(tables / "Image_table.csv")
    image.rename(columns={" Image_ID": "Image_ID", " Image_name": "Image_name",
                          " Predicted_viewpoint": "Predicted_viewpoint",
                          " Quality_check": "Quality_check"}, inplace=True)
    image["Adv_ID"] = image["Image_ID"].apply(lambda s: "$$".join(str(s).split("$$")[:2]))
    image.drop_duplicates(subset=["Adv_ID"], inplace=True)
    return ad, price, image


def build_physical(tables: Path) -> pd.DataFrame:
    """复刻官方 cell 25/27：同车型补齐 -> 手工修正 -> ±50 抖动。"""
    phys = pd.read_csv(tables / "Ad_table (extra).csv")
    phys.rename(columns={" Genmodel_ID": "Genmodel_ID", " Genmodel": "Genmodel"}, inplace=True)
    phys.loc[phys["Genmodel_ID"] == "69_36", "Wheelbase"] = 2612
    phys.loc[phys["Genmodel_ID"] == "29_20", "Wheelbase"] = 2788

    # 同车型取第一个非空且 >0 的值，语义等价于官方的逐行查找
    for attr in PHYS_COLS:
        first_valid = phys.groupby("Genmodel_ID")[attr].transform(
            lambda s: s[(s.notna()) & (s > 0)].iloc[0] if ((s.notna()) & (s > 0)).any() else np.nan
        )
        missing = phys[attr].isna() | (phys[attr] == 0)
        phys.loc[missing, attr] = first_valid[missing]

    # 官方按行依次对 4 个属性抖动，保持同样的随机顺序
    random.seed(2022)
    for attr in PHYS_COLS:
        phys[attr] = phys[attr].apply(lambda x: x + random.randint(-50, 50))

    return phys[["Adv_ID"] + PHYS_COLS]


def build_frame(tables: Path) -> pd.DataFrame:
    ad, price, image = read_tables(tables)
    phys = build_physical(tables)

    df = ad.merge(
        price[["Genmodel_ID", "Entry_price", "Year"]],
        left_on=["Genmodel_ID", "Reg_year"], right_on=["Genmodel_ID", "Year"],
    )
    df = df.merge(image[["Adv_ID", "Image_name", "Predicted_viewpoint"]], on="Adv_ID")
    df.dropna(inplace=True)
    df["Engine_size"] = df["Engin_size"].astype(str).str.rstrip("L").astype(float)
    df.drop(columns=["Engin_size"], inplace=True)
    df = df.merge(phys, on="Adv_ID", how="inner")

    for col in ["Runned_Miles", "Price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=CON_COLS, inplace=True)

    # 过滤车型样本数 < 100，并重映射标签 0..K-1
    counts = df["Genmodel_ID"].value_counts()
    keep = counts[counts >= 100].index
    df = df[df["Genmodel_ID"].isin(keep)].copy()
    label_map = {gid: i for i, gid in enumerate(df["Genmodel_ID"].unique())}
    df["label"] = df["Genmodel_ID"].map(label_map)
    return df


def split_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.set_index("Adv_ID")
    ids = df.index.tolist()
    labels = df["Genmodel_ID"]
    train_set, test_ids = train_test_split(
        ids, test_size=0.5, random_state=2022, stratify=labels,
    )
    train_ids, val_ids = train_test_split(
        train_set, test_size=0.2, random_state=2022, stratify=labels.loc[train_set],
    )
    return (df.loc[train_ids].reset_index(),
            df.loc[val_ids].reset_index(),
            df.loc[test_ids].reset_index())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/backup01/caiwang/DVM"))
    parser.add_argument("--out", type=Path, default=Path("/backup01/caiwang/prism/data/dvm"))
    args = parser.parse_args()

    tables = args.data_root / "tables_V2.0"
    df = build_frame(tables)
    # 类别编码：全量按出现顺序，与官方 category.cat.codes 一致
    cat_mapping = {}
    for col in CAT_COLS:
        codes, uniques = pd.factorize(df[col].astype(str))
        df[col] = codes
        cat_mapping[col] = [str(u) for u in uniques]
    card = {c: len(cat_mapping[c]) for c in CAT_COLS}
    train, val, test = split_frame(df)
    print(f"rows: train={len(train)} val={len(val)} test={len(test)} total={len(df)}")


    # 13 个连续列统一标准化，统计只来自训练集
    con_mean = train[CON_ALL].mean()
    con_std = train[CON_ALL].std().replace(0, 1.0)
    for part in (train, val, test):
        part[CON_ALL] = (part[CON_ALL] - con_mean) / con_std

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    keep_cols = CAT_COLS + CON_ALL + ["Adv_ID", "label", "Image_name", "Predicted_viewpoint"]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[keep_cols].to_csv(out / f"{name}.csv", index=False)

    meta = {
        "cat_cols": CAT_COLS,
        "con_cols": CON_ALL,
        "cat_cardinalities": [card[c] for c in CAT_COLS],
        "cat_mapping": cat_mapping,
        "con_mean": [float(x) for x in con_mean],
        "con_std": [float(x) for x in con_std],
        "num_classes": int(train["label"].max() + 1),
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "data_root": str(args.data_root),
        "image_dir": str(args.data_root / "resized_DVM"),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # T0.3 的 PLE bins：只在训练集算
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from prism.models.backbones import compute_bins_for_tensor
    train_con = torch.tensor(train[CON_ALL].to_numpy(dtype=np.float32))
    torch.save(compute_bins_for_tensor(train_con), out / "bins.pt")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
