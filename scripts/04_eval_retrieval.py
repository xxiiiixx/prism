#!/usr/bin/env python
"""全库检索评估：val 查训练集缓存，算 Hit@K / Precision@K / Recall@K。

用法:
    python scripts/04_eval_retrieval.py ckpt=.../best_e482.ckpt
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prism.data.datasets import DVMDataset  # noqa: E402
from prism.models.stage1_module import Stage1Module  # noqa: E402


@torch.no_grad()
def retrieval_metrics(core, cache, loader, device, k=5, chunk=512):
    """逐块算 Query 对全库的 Top-K，返回命中统计。"""
    db_spec = cache["spec"].to(device)
    db_img = cache["image"].to(device)
    db_ent = cache["entity_id"].to(device)
    db_label = cache["label"].to(device)

    hits, precisions, recalls = [], [], []
    for batch in loader:
        mask = batch["mask"].to(device)
        out = core(
            batch["clean_image"].to(device),
            batch["x_cat"].to(device),
            batch["x_con"].to(device),
            mask,
        )
        q_spec, q_img = out["spec"], out["image"]
        alpha = 1.0 - mask.float().mean(dim=1)

        for start in range(0, q_spec.shape[0], chunk):
            end = min(start + chunk, q_spec.shape[0])
            sim = (alpha[start:end, None] * (q_spec[start:end] @ db_spec.t())
                   + (1 - alpha[start:end, None]) * (q_img[start:end] @ db_img.t()))
            block = batch["entity_id"][start:end, None].to(device) == db_ent[None, :]
            sim = sim.masked_fill(block, float("-inf"))
            topk = sim.topk(k, dim=-1).indices

            # 命中：邻居 label 与 Query label 相同
            q_label = batch["label"][start:end].to(device)[:, None]
            match = (db_label[topk] == q_label)
            hits.append(match.any(dim=1).float())
            precisions.append(match.float().mean(dim=1))
            # Recall 分母：库里同车型且不同广告的数量
            total_same = ((db_label == q_label) & ~block).sum(dim=1).clamp_min(1)
            recalls.append(match.float().sum(dim=1) / total_same)

    return {
        "hit@k": torch.cat(hits).mean().item(),
        "precision@k": torch.cat(precisions).mean().item(),
        "recall@k": torch.cat(recalls).mean().item(),
        "n_query": int(sum(t.numel() for t in hits)),
    }


@hydra.main(version_base=None, config_path="../configs", config_name="stage1")
def main(cfg: DictConfig) -> None:
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    data_root = Path(cfg.dataset.root)
    cache_path = Path(cfg.root) / "data" / "dvm" / "cache" / f"{cfg.cache_name or 'cache'}.pt"
    cache = torch.load(cache_path, map_location="cpu")
    print(f"db: {cache['image'].shape[0]} samples from {cache_path}")

    model = Stage1Module.load_from_checkpoint(cfg.ckpt, map_location="cpu")
    core = model.ema.ema
    core.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core.to(device)

    masks = torch.load(data_root / "masks" / f"{cfg.dataset.val_mask}.pt").numpy()
    ds = DVMDataset(data_root, "val", train=False,
                    image_size=cfg.dataset.image_size, fixed_masks=masks)
    loader = DataLoader(ds, batch_size=cfg.dataset.batch_size, shuffle=False,
                        num_workers=0, pin_memory=True)

    res = retrieval_metrics(core, cache, loader, device, k=5)
    entry = {"split": "val", "mask": cfg.dataset.val_mask, "k": 5,
             "db": str(cache_path), **res}
    print(json.dumps(entry, ensure_ascii=False, indent=2))

    (run_dir / "results.json").write_text(
        json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
