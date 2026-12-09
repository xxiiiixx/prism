"""NCA 候选队列：存图像/表格两路检索向量 + 表格值 + 广告 ID。"""

from __future__ import annotations

from typing import Optional

import torch


class MemoryQueue:
    """环形缓冲，按 Stage 2 检索口径同时保存 image 和 spec 两路向量。"""

    def __init__(self, dim: int, n_cat: int, n_con: int,
                 size: int = 4096) -> None:
        self.size = size
        self.spec = torch.zeros(size, dim)
        self.image = torch.zeros(size, dim)
        self.cat = torch.zeros(size, n_cat, dtype=torch.long)
        self.con = torch.zeros(size, n_con)
        self.entity = torch.zeros(size, dtype=torch.long)
        self.ptr = 0
        self.filled = 0

    def push(self, spec: torch.Tensor, image: torch.Tensor,
             cat: torch.Tensor, con: torch.Tensor, entity: torch.Tensor) -> None:
        n = spec.shape[0]
        if n > self.size:
            spec, image, cat, con, entity = (
                spec[-self.size:], image[-self.size:], cat[-self.size:],
                con[-self.size:], entity[-self.size:],
            )
            n = self.size
        end = self.ptr + n
        if end <= self.size:
            sl = slice(self.ptr, end)
            self.spec[sl] = spec.detach().cpu()
            self.image[sl] = image.detach().cpu()
            self.cat[sl] = cat.detach().cpu()
            self.con[sl] = con.detach().cpu()
            self.entity[sl] = entity.detach().cpu()
        else:
            first = self.size - self.ptr
            self.spec[self.ptr:] = spec[:first].detach().cpu()
            self.image[self.ptr:] = image[:first].detach().cpu()
            self.cat[self.ptr:] = cat[:first].detach().cpu()
            self.con[self.ptr:] = con[:first].detach().cpu()
            self.entity[self.ptr:] = entity[:first].detach().cpu()
            rest = n - first
            self.spec[:rest] = spec[first:].detach().cpu()
            self.image[:rest] = image[first:].detach().cpu()
            self.cat[:rest] = cat[first:].detach().cpu()
            self.con[:rest] = con[first:].detach().cpu()
            self.entity[:rest] = entity[first:].detach().cpu()
        self.ptr = (self.ptr + n) % self.size
        self.filled = min(self.filled + n, self.size)

    def get(self, device: Optional[torch.device] = None):
        out = (
            self.spec[:self.filled],
            self.image[:self.filled],
            self.cat[:self.filled],
            self.con[:self.filled],
            self.entity[:self.filled],
        )
        if device is None:
            return out
        return tuple(t.to(device) for t in out)

    def __len__(self) -> int:
        return self.filled
