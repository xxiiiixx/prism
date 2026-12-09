"""Stage 1 离线缓存的读取接口。"""

from __future__ import annotations

from pathlib import Path

import torch


class CacheIndex:
    """按 topk 下标取候选向量与表格值，全部常驻指定设备。"""

    def __init__(self, cache_path: str | Path, device: str | torch.device = "cpu",
                 load_pooled: bool = False) -> None:
        data = torch.load(cache_path, map_location="cpu")
        self.spec = data["spec"].to(device)
        self.image = data["image"].to(device)
        self.pooled = data["pooled"].to(device) if load_pooled else None
        self.cat = data["cat"].to(device)
        self.con = data["con"].to(device)
        self.entity = data["entity_id"].to(device)
        self.label = data["label"].to(device)
        self.topk = data["topk"].to(device)
        self.device = device

    def __len__(self) -> int:
        return self.spec.shape[0]

    def candidates(self, idx: torch.Tensor) -> torch.Tensor:
        """返回 (B, 50) 候选下标。"""
        return self.topk[idx]

    def tables(self, idx: torch.Tensor):
        """返回邻居的类别列与连续列。"""
        return self.cat[idx], self.con[idx]
