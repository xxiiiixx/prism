#!/usr/bin/env python
"""Stage 1 插补缺失率/机制扫描：val × (机制, 缺失率) 网格。

用法:
    python scripts/05_eval_stage1_sweep.py ckpt=.../best_e482.ckpt cache_name=dvm_plr_e482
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
from omegaconf import DictConfig, ListConfig
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prism.data.datasets import DVMDataset  # noqa: E402
from prism.evaluation.distribution_metrics import (  # noqa: E402
    correlation_error,
    wasserstein_metrics,
)
from prism.evaluation.point_metrics import point_metrics  # noqa: E402
from prism.models.stage1_module import Stage1Module  # noqa: E402

SCENARIOS = [
    ("mcar", 0.1), ("mcar", 0.3), ("mcar", 0.5), ("mcar", 0.7), ("mcar", 0.9),
    ("mar", 0.5), ("mnar", 0.5), ("rfm", 0.5), ("mifm", 0.5), ("lifm", 0.5),
]


@torch.no_grad()
def impute(core, cache, tr_cat, tr_con, loader, device, n_cat, k=5, tau=0.1):
    db_spec = cache["spec"].to(device)
    db_img = cache["image"].to(device)
    db_ent = cache["entity_id"].to(device)
    tr_cat = tr_cat.to(device)
    tr_con = tr_con.to(device)
    cards = [int(tr_cat[:, j].max()) + 1 for j in range(n_cat)]

    preds, truths, masks = [], [], []
    for batch in loader:
        mask = batch["mask"].to(device)
        out = core(batch["clean_image"].to(device), batch["x_cat"].to(device),
                   batch["x_con"].to(device), mask)
        alpha = 1.0 - mask.float().mean(dim=1)
        sim = (alpha[:, None] * (out["spec"] @ db_spec.t())
               + (1 - alpha[:, None]) * (out["image"] @ db_img.t()))
        block = batch["entity_id"].to(device)[:, None] == db_ent[None, :]
        sim = sim.masked_fill(block, float("-inf"))
        topk = sim.topk(k, dim=-1).indices
        p = F.softmax(sim.gather(1, topk) / tau, dim=1)

        nb_cat = tr_cat[topk]
        pred_con = torch.einsum("bk,bkc->bc", p, tr_con[topk])
        pred_cat = []
        for j, card in enumerate(cards):
            oh = F.one_hot(nb_cat[:, :, j], num_classes=card).float()
            pred_cat.append(torch.einsum("bk,bkc->bc", p, oh).argmax(1).float())
        pred_cat = torch.stack(pred_cat, dim=1)

        preds.append(torch.cat([pred_cat, pred_con], 1).cpu().numpy())
        truths.append(torch.cat([batch["x_cat"].float(), batch["x_con"]], 1).numpy())
        masks.append(batch["mask"].numpy())
    return np.concatenate(preds), np.concatenate(truths), np.concatenate(masks)


def metrics(imputed, truth, mask, n_cat, meta):
    point = point_metrics(imputed, truth, mask, n_cat,
                          con_mean=np.array(meta["con_mean"]),
                          con_std=np.array(meta["con_std"]))
    point.pop("physical_per_col", None)
    dist = wasserstein_metrics(imputed, truth, mask, n_cat)
    dist.pop("wd_per_col", None)
    corr = correlation_error(np.where(mask, imputed, truth), truth, n_cat)
    return {**point, **dist, **corr}


@hydra.main(version_base=None, config_path="../configs", config_name="stage1")
def main(cfg: DictConfig) -> None:
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    root = Path(cfg.dataset.root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    n_cat = len(meta["cat_cols"])

    cache = torch.load(Path(cfg.root) / "data" / "dvm" / "cache" / f"{cfg.cache_name}.pt",
                       map_location="cpu")
    train_df = pd.read_csv(root / "train.csv")
    tr_cat = torch.as_tensor(train_df[meta["cat_cols"]].to_numpy(np.int64)).clone()
    tr_con = torch.as_tensor(train_df[meta["con_cols"]].to_numpy(np.float32)).clone()

    model = Stage1Module.load_from_checkpoint(cfg.ckpt, map_location="cpu")
    core = model.ema.ema.eval().cuda()
    device = next(core.parameters()).device

    rows = []
    print(f"{'mech':>6} {'rate':>5} {'rmse':>7} {'mae':>7} {'acc':>7} {'f1':>7} {'wd':>7} {'corr':>7}")
    for mech, rate in SCENARIOS:
        mp = root / "masks" / f"val_{mech}_{rate}.pt"
        if not mp.exists():
            print(f"skip {mech} {rate}: no mask")
            continue
        masks = torch.load(mp).numpy()
        ds = DVMDataset(root, "val", train=False, image_size=cfg.dataset.image_size,
                        fixed_masks=masks)
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        imp, truth, mask = impute(core, cache, tr_cat, tr_con, loader, device, n_cat, k=5)
        m = metrics(imp, truth, mask, n_cat, meta)
        rows.append({"mech": mech, "rate": rate, **m})
        print(f"{mech:>6} {rate:>5} {m['rmse']:>7.3f} {m['mae']:>7.3f} "
              f"{m['acc']:>7.3f} {m['macro_f1']:>7.3f} {m['wd_mean']:>7.3f} "
              f"{m['corr_frobenius']:>7.3f}")

    (run_dir / "sweep.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print("saved", run_dir / "sweep.json")


if __name__ == "__main__":
    main()
