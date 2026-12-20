"""Stage 1 离线检索缓存：编码支持集 + 屏蔽 entity 的 Top-K 候选。"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


@torch.no_grad()
def encode_dataset(core, loader, device) -> dict:
    """遍历完整数据（干净图 + 完整表），返回归一化特征与元信息。"""
    keys = ["image", "spec", "pooled"]
    collected = {k: [] for k in keys}
    entities, labels = [], []
    for batch in loader:
        image = batch["clean_image"].to(device)
        x_cat = batch["x_cat"].to(device)
        x_con = batch["x_con"].to(device)
        mask = torch.zeros_like(batch["mask"], device=device)
        out = core(image, x_cat, x_con, mask)
        for k in keys:
            collected[k].append(out[k].cpu())
        entities.append(batch["entity_id"])
        labels.append(batch["label"])

    feats = {}
    for k in keys:
        v = torch.cat(collected[k], dim=0)
        feats[k] = F.normalize(v, dim=-1) if k != "pooled" else v
    return {
        **feats,
        "entity_id": torch.cat(entities),
        "label": torch.cat(labels),
    }


@torch.no_grad()
def build_topk_5050(spec: torch.Tensor, image: torch.Tensor,
                    entity: torch.Tensor, k: int = 50,
                    chunk: int = 512) -> torch.Tensor:
    """GPU 算相似度，CPU numpy 排序：避开 torch.topk 的崩溃，也避开 CPU BLAS 慢。"""
    import numpy as np
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec_d = spec.to(dev)
    image_d = image.to(dev)
    ent_np = entity.detach().cpu().numpy()
    n = spec.shape[0]
    k = min(k, n - 1)
    indices = np.empty((n, k), dtype=np.int64)
    with torch.no_grad():
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            sim = (0.5 * (spec_d[start:end] @ spec_d.t())
                   + 0.5 * (image_d[start:end] @ image_d.t()))
            sim = sim.float().cpu().numpy()
            sim[ent_np[start:end, None] == ent_np[None, :]] = -np.inf
            part = np.argpartition(-sim, k, axis=1)[:, :k]
            vals = np.take_along_axis(sim, part, axis=1)
            order = vals.argsort(axis=1)[:, ::-1]
            indices[start:end] = np.take_along_axis(part, order, axis=1)
    return torch.from_numpy(indices)


def build_topk(feats: torch.Tensor, entity: torch.Tensor,
               k: int = 50, chunk: int = 512) -> torch.Tensor:
    """分块算 Top-K，屏蔽同 entity（含自身），返回 (N, k) 下标。"""
    n = feats.shape[0]
    k = min(k, n - 1)
    indices = torch.empty(n, k, dtype=torch.long)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sim = feats[start:end] @ feats.t()
        same = entity[start:end, None] == entity[None, :]
        sim = sim.masked_fill(same, float("-inf"))
        indices[start:end] = sim.topk(k, dim=1).indices
    return indices


@torch.no_grad()
def build_support_index(core, loader, device, out_dir: str | Path,
                        name: str = "support_index", tables=None) -> Path:
    """编码训练集为磁盘 Support 索引（无 topk 下标）。

    输入: core, loader, device, 输出目录与表格张量
    输出: 保存 spec/image/entity_id/label/cat/con 的 .pt 路径
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    encoded = encode_dataset(core, loader, device)
    data = {
        "spec": encoded["spec"],
        "image": encoded["image"],
        "entity_id": encoded["entity_id"],
        "label": encoded["label"],
    }
    if tables is not None:
        data["cat"], data["con"] = tables
    path = out_dir / f"{name}.pt"
    torch.save(data, path)
    return path


def build_cache(core, loader, device, out_dir: str | Path,
                topk: int = 50, name: str = "cache",
                tables=None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = encode_dataset(core, loader, device)
    if tables is not None:
        data["cat"], data["con"] = tables

    # 粗排：0.5·cos(spec) + 0.5·cos(image)，与推理公式一致
    top = build_topk_5050(data["spec"], data["image"],
                          data["entity_id"], k=topk)
    data["topk"] = top

    path = out_dir / f"{name}.pt"
    torch.save(data, path)
    return path
