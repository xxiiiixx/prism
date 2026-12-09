"""T1.1 验收：DVM 数据产物与 Dataset（全局 id、固定掩码、两视图、负样本）。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from prism.data.datasets import DVMDataset

ROOT = Path("/backup01/caiwang/prism/data/dvm")
META = json.loads((ROOT / "meta.json").read_text(encoding="utf-8"))


def test_rows_match_official():
    assert META["rows"]["train"] == 70565
    assert META["rows"]["val"] == 17642
    assert META["rows"]["test"] == 88207
    assert sum(META["rows"].values()) == 176414


def test_feature_columns_and_mapping():
    assert len(META["cat_cols"]) == 4
    assert len(META["con_cols"]) == 13
    assert len(META["cat_mapping"]["Color"]) == META["cat_cardinalities"][0]
    df = pd.read_csv(ROOT / "val.csv")
    assert all(c in df.columns for c in META["cat_cols"] + META["con_cols"])


def test_entity_id_disjoint_splits():
    ids = {s: set(pd.read_csv(ROOT / f"{s}.csv")["Adv_ID"]) for s in ["train", "val", "test"]}
    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])


def test_entity_id_global_hash_no_collision():
    # 全局哈希 id 跨 split 不能撞号
    sets = {}
    for split in ["train", "val", "test"]:
        ds = DVMDataset(ROOT, split, train=False)
        sets[split] = set(ds.entity_ids.tolist())
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])


def test_dataset_shapes():
    ds = DVMDataset(ROOT, "val", train=False)
    item = ds[0]
    assert item["view1"].shape == (3, 128, 128)
    assert item["view2"].shape == (3, 128, 128)
    assert item["clean_image"].shape == (3, 128, 128)
    assert item["x_cat"].shape == (4,)
    assert item["x_con"].shape == (13,)
    assert item["corrupt_cat"].shape == (4,)
    assert item["masked_con"].shape == (13,)
    assert item["mask"].shape == (17,)
    assert isinstance(item["entity_id"], int)
    assert Path(item["path"]).exists()


def test_fixed_masks_used_for_eval():
    base = DVMDataset(ROOT, "val", train=False)
    masks = np.zeros((len(base), 17), dtype=bool)
    masks[:, 0] = True
    ds = DVMDataset(ROOT, "val", train=False, fixed_masks=masks)
    item = ds[0]
    assert bool(item["mask"][0]) is True
    assert int(item["mask"].sum()) == 1


def test_two_views_differ_in_train():
    ds = DVMDataset(ROOT, "train", train=True)
    assert any(not torch.equal(ds[i]["view1"], ds[i]["view2"]) for i in range(5))


def test_mask_ratio():
    ds = DVMDataset(ROOT, "val", train=False)
    ratios = [ds[i]["mask"].float().mean().item() for i in range(200)]
    assert abs(sum(ratios) / len(ratios) - 0.5) < 0.08


def test_random_replace_not_masked():
    # replace_random_rate>0 时，随机替换的位置不能被 mask 覆盖
    ds = DVMDataset(ROOT, "train", train=True,
                    replace_special_rate=0.5, replace_random_rate=0.5)
    found = False
    for i in range(20):
        item = ds[i]
        x = torch.cat([item["x_cat"].float(), item["x_con"]])
        m = torch.cat([item["masked_cat"].float(), item["masked_con"]])
        if ((x != m) & ~item["mask"]).any():
            found = True
            break
    assert found


def test_corrupt_ratio():
    np.random.seed(0)
    ds = DVMDataset(ROOT, "val", train=False)
    diff = total = 0
    for i in range(100):
        item = ds[i]
        x = torch.cat([item["x_cat"].float(), item["x_con"]])
        c = torch.cat([item["corrupt_cat"].float(), item["corrupt_con"]])
        diff += (x != c).sum().item()
        total += x.numel()
    assert 0.2 < diff / total < 0.4


def test_train_con_normalized_by_train_stats():
    train = pd.read_csv(ROOT / "train.csv")
    con = train[META["con_cols"]]
    assert (con.mean().abs() < 1e-3).all()
    assert ((con.std() - 1).abs() < 1e-3).all()
