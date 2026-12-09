#!/usr/bin/env python
"""Stage 1 直接插补评估：检索 Top-K 邻居，加权平均其表格值。

用法:
    python scripts/05_eval_stage1_imputation.py ckpt=.../best_e482.ckpt cache_name=dvm_plr_e482
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prism.data.datasets import DVMDataset  # noqa: E402
from prism.evaluation.distribution_metrics import (  # noqa: E402
    correlation_error,
    wasserstein_metrics,
)
from prism.evaluation.point_metrics import point_metrics  # noqa: E402
from prism.models.stage1_module import Stage1Module  # noqa: E402


@torch.no_grad()
def impute_from_cache(core, cache, train_cat, train_con, loader, device,
                      n_cat, k, tau=0.1):
    """检索 Top-K 后按 softmax 权重加权邻居表格值。"""
    db_spec = cache["spec"].to(device)
    db_img = cache["image"].to(device)
    db_ent = cache["entity_id"].to(device)
    tr_cat = torch.as_tensor(train_cat, device=device)
    tr_con = torch.as_tensor(train_con, device=device)
    cards = [int(tr_cat[:, j].max()) + 1 for j in range(n_cat)]

    preds, truths, masks = [], [], []
    for batch in loader:
        mask = batch["mask"].to(device)
        out = core(batch["clean_image"].to(device), batch["x_cat"].to(device),
                   batch["x_con"].to(device), mask)
        alpha = 1.0 - mask.float().mean(dim=1)
        sim = (alpha[:, None] * (out["spec"] @ db_spec.t())
               + (1 - alpha[:, None]) * (out["image"] @ db_img.t()))
        block = batch["entity_id"].cuda()[:, None] == db_ent[None, :]
        sim = sim.masked_fill(block, float("-inf"))
        topk = sim.topk(k, dim=-1).indices             # (B, k)
        p = F.softmax(sim.gather(1, topk) / tau, dim=1)

        nb_cat = tr_cat[topk]                          # (B, k, n_cat)
        nb_con = tr_con[topk]                          # (B, k, n_con)
        pred_con = torch.einsum("bk,bkc->bc", p, nb_con)

        pred_cat = []
        for j, card in enumerate(cards):
            oh = F.one_hot(nb_cat[:, :, j], num_classes=card).float()
            probs = torch.einsum("bk,bkc->bc", p, oh)
            pred_cat.append(probs.argmax(dim=1).float())
        pred_cat = torch.stack(pred_cat, dim=1)

        preds.append(torch.cat([pred_cat, pred_con], dim=1).cpu().numpy())
        truths.append(torch.cat([batch["x_cat"].float(), batch["x_con"]], dim=1).numpy())
        masks.append(batch["mask"].numpy())

    return (np.concatenate(preds), np.concatenate(truths), np.concatenate(masks))


def main_metrics(imputed, truth, mask, n_cat, meta):
    out = {"point": point_metrics(imputed, truth, mask, n_cat,
                                  con_mean=np.array(meta["con_mean"]),
                                  con_std=np.array(meta["con_std"]))}
    out["point"].pop("physical_per_col", None)
    out["dist"] = wasserstein_metrics(imputed, truth, mask, n_cat)
    out["dist"].pop("wd_per_col", None)
    out["corr"] = correlation_error(np.where(mask, imputed, truth), truth, n_cat)
    return out


@hydra.main(version_base=None, config_path="../configs", config_name="stage1")
def main(cfg: DictConfig) -> None:
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    root = Path(cfg.dataset.root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    n_cat = len(meta["cat_cols"])

    cache = torch.load(Path(cfg.root) / "data" / "dvm" / "cache" / f"{cfg.cache_name}.pt",
                       map_location="cpu")
    train_df = pd.read_csv(root / "train.csv")
    train_cat = train_df[meta["cat_cols"]].to_numpy(np.int64)
    train_con = train_df[meta["con_cols"]].to_numpy(np.float32)

    model = Stage1Module.load_from_checkpoint(cfg.ckpt, map_location="cpu")
    core = model.ema.ema.eval().cuda()

    masks = torch.load(root / "masks" / f"{cfg.dataset.val_mask}.pt").numpy()
    ds = DVMDataset(root, "val", train=False, image_size=cfg.dataset.image_size,
                    fixed_masks=masks)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)

    results = {}
    truth = mask = None
    for k in (5, 50):
        imputed, truth, mask = impute_from_cache(
            core, cache, train_cat, train_con, loader, core_device(core), n_cat, k)
        results[f"stage1_top{k}"] = main_metrics(imputed, truth, mask, n_cat, meta)
        print(f"K={k}:", json.dumps(results[f"stage1_top{k}"]["point"], ensure_ascii=False))

    # mean baseline：连续列用训练集均值，类别列用训练集众数
    mean_cat = np.stack([np.bincount(train_cat[:, j]).argmax() for j in range(n_cat)])
    mean_con = train_con.mean(axis=0)
    base = np.concatenate([np.tile(mean_cat, (len(truth), 1)),
                           np.tile(mean_con, (len(truth), 1))], axis=1)
    results["mean_baseline"] = main_metrics(base, truth, mask, n_cat, meta)
    print("mean:", json.dumps(results["mean_baseline"]["point"], ensure_ascii=False))

    (run_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", run_dir / "results.json")


def core_device(core):
    return next(core.parameters()).device


if __name__ == "__main__":
    main()
