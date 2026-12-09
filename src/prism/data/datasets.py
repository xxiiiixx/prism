"""DVM 图文配对数据集。

输入: /backup01/caiwang/prism/data/dvm/{split}.csv + meta.json
输出: 两视图 + 干净图、原始表格、掩码、ITC 负样本、entity_id、标签、路径

与官方 TIP 的差异:
- entity_id 用全局哈希，跨 split 不碰撞，供 Stage 2 检索屏蔽
- 支持 fixed_masks，验证/测试用固定掩码，保证所有基线可比
- 始终返回 clean_image，Stage 1 的 EMA Key 端用它
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from prism.data.transforms import build_eval_transform, build_train_transform


def stable_id(text: str) -> int:
    """Adv_ID -> 全局稳定的 64 位整数，跨 split 不重复。"""
    digest = hashlib.blake2b(str(text).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


class DVMDataset(Dataset):
    """一图一表的 DVM 数据集。

    参数默认值与官方 DVM 配置一致:
        corruption_rate=0.3, replace_special_rate=0.5, replace_random_rate=0.0,
        augmentation_rate=0.95
    PRISM 训练时把 augmentation_rate 设为 0.0，让 view2 恒为干净图。
    """

    def __init__(self, root: str | Path, split: str = "train",
                 image_size: int = 128, train: Optional[bool] = None,
                 transform=None, eval_transform=None,
                 corruption_rate: float = 0.3,
                 replace_special_rate: float = 0.5,
                 replace_random_rate: float = 0.0,
                 augmentation_rate: float = 0.95,
                 fixed_masks: Optional[np.ndarray] = None,
                 train_masker=None) -> None:
        self.root = Path(root)
        self.split = split
        self.df = pd.read_csv(self.root / f"{split}.csv")
        self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        self.image_dir = Path(self.meta["image_dir"])
        self.cat_cols = self.meta["cat_cols"]
        self.con_cols = self.meta["con_cols"]
        self.n_cat = len(self.cat_cols)

        # 预转纯 Python / NumPy，避免 __getitem__ 里反复构造 Series
        self.image_names = self.df["Image_name"].astype(str).tolist()
        self.labels = self.df["label"].to_numpy(dtype=np.int64)
        self.adv_ids = self.df["Adv_ID"].astype(str).tolist()
        # 全局哈希：同一 Adv_ID 跨 split 得到同一个 id，不同 Adv_ID 不会撞号
        self.entity_ids = np.array([stable_id(x) for x in self.adv_ids], dtype=np.int64)

        # 拼接顺序: 类别在前、连续在后，与 csv 一致
        self.raw = self.df[self.cat_cols + self.con_cols].to_numpy(dtype=np.float32)
        # 边缘分布: 当前 split 每列的全部取值，供 corrupt / 随机替换采样
        self.marginal = [self.raw[:, j] for j in range(self.raw.shape[1])]

        self.corruption_rate = corruption_rate
        self.replace_special_rate = replace_special_rate
        self.replace_random_rate = replace_random_rate
        self.augmentation_rate = augmentation_rate
        self.fixed_masks = None if fixed_masks is None else np.asarray(fixed_masks, dtype=bool)
        # 训练期动态掩码器（如 DynamicMasker），优先于 _mask
        self.train_masker = train_masker

        is_train = split == "train" if train is None else train
        self.is_train = is_train
        self.transform = transform or build_train_transform(image_size)
        self.eval_transform = eval_transform or build_eval_transform(image_size)

    def __len__(self) -> int:
        return len(self.image_names)

    def _image_path(self, image_name: str) -> Path:
        # 官方目录: resized_DVM/厂商/车型/年/颜色/文件名
        parts = image_name.split("$$")
        return self.image_dir.joinpath(*parts[:4], image_name)

    def _corrupt(self, row: np.ndarray) -> np.ndarray:
        # ITC 负样本: 随机选 corruption_rate 比例位置，用该列边缘分布替换
        out = row.copy()
        k = int(len(row) * self.corruption_rate)
        if k == 0:
            return out
        for j in np.random.choice(len(row), size=k, replace=False):
            out[j] = np.random.choice(self.marginal[j])
        return out

    def _mask(self, row: np.ndarray):
        # MTR 掩码: 随机选 replace_special+replace_random 比例位置
        n = len(row)
        total = self.replace_special_rate + self.replace_random_rate
        out = row.copy()
        mask = np.zeros(n, dtype=bool)
        if total <= 0:
            return out, mask

        idx = np.random.choice(n, size=round(n * total), replace=False)
        num_random = int(len(idx) * self.replace_random_rate / total)
        # 随机替换的位置改数值、不置 mask，否则会被 mask_token 覆盖掉
        for j in idx[:num_random]:
            out[j] = np.random.choice(self.marginal[j])
        mask[idx[num_random:]] = True
        return out, mask

    def __getitem__(self, i: int) -> dict:
        path = self._image_path(self.image_names[i])
        image = np.array(Image.open(path).convert("RGB"))

        clean = self.eval_transform(image=image)["image"]
        if self.is_train:
            # 官方: 第一视图必增强；第二视图按 augmentation_rate 概率增强
            view1 = self.transform(image=image)["image"]
            if random.random() < self.augmentation_rate:
                view2 = self.transform(image=image)["image"]
            else:
                view2 = clean
        else:
            view1 = view2 = clean

        x = self.raw[i]
        corrupted = self._corrupt(x)
        if self.fixed_masks is not None and not self.is_train:
            # 验证/测试用预生成的固定掩码，保证所有基线看到同一批缺失位置
            masked = x
            mask = self.fixed_masks[i]
        elif self.is_train and self.train_masker is not None:
            # 训练期动态混合掩码：每次调用随机采样
            masked = x
            mask = self.train_masker(x)
        else:
            masked, mask = self._mask(x)

        def _cat(v):
            return torch.tensor(v[: self.n_cat].astype("int64"), dtype=torch.long)

        def _con(v):
            return torch.tensor(v[self.n_cat:], dtype=torch.float32)

        return {
            "view1": view1,
            "view2": view2,
            "clean_image": clean,
            "x_cat": _cat(x),
            "x_con": _con(x),
            "corrupt_cat": _cat(corrupted),
            "corrupt_con": _con(corrupted),
            "masked_cat": _cat(masked),
            "masked_con": _con(masked),
            "mask": torch.from_numpy(mask),
            "entity_id": int(self.entity_ids[i]),
            "label": int(self.labels[i]),
            "row_idx": i,
            "path": str(path),
        }
