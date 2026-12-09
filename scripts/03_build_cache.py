#!/usr/bin/env python
"""Stage 1 离线检索缓存（T3.3）。

用法:
    python scripts/03_build_cache.py ckpt=/path/to/best.ckpt
    python scripts/03_build_cache.py src=random   # 用随机权重验证流程
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

os.environ["TMPDIR"] = "/backup01/caiwang/tmp"
tempfile.tempdir = "/backup01/caiwang/tmp"
from pathlib import Path

import hydra
import torch
import torch.multiprocessing as mp
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prism.data.datasets import DVMDataset  # noqa: E402
from prism.models.retrieval.cache_builder import build_cache  # noqa: E402
from prism.models.stage1_module import Stage1Module  # noqa: E402

mp.set_sharing_strategy("file_system")


@hydra.main(version_base=None, config_path="../configs", config_name="stage1")
def main(cfg: DictConfig) -> None:
    data_root = Path(cfg.dataset.root)
    out_dir = Path(cfg.root) / "data" / "dvm" / "cache"
    meta = json.loads((data_root / "meta.json").read_text(encoding="utf-8"))

    if cfg.get("ckpt"):
        model = Stage1Module.load_from_checkpoint(cfg.ckpt, map_location="cpu")
    else:
        # 随机权重，仅供流程验证
        model = Stage1Module(
            n_cat=len(meta["cat_cols"]),
            n_con=len(meta["con_cols"]),
            cat_cardinalities=meta["cat_cardinalities"],
            d_model=cfg.model.d_model,
            projection_dim=cfg.model.projection_dim,
            num_heads=cfg.model.num_heads,
            num_layers=cfg.model.num_layers,
            con_embedder_kind=cfg.model.con_embedder_kind,
            pretrained_image=False,
        )

    core = model.ema.ema
    core.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core.to(device)

    ds = DVMDataset(data_root, "train", train=False, image_size=cfg.dataset.image_size)
    loader = DataLoader(ds, batch_size=cfg.dataset.batch_size, shuffle=False,
                        num_workers=cfg.dataset.num_workers, pin_memory=True)
    if cfg.get('limit_batches'):
        from itertools import islice
        loader = islice(loader, int(cfg.limit_batches))

    cache_name = cfg.get("cache_name") or "cache"

    # 缓存同时存表格值，Stage 2 精排直接用
    import numpy as np
    import pandas as pd
    train_df = pd.read_csv(data_root / "train.csv")
    cat = torch.as_tensor(train_df[meta["cat_cols"]].to_numpy(np.int64)).clone()
    con = torch.as_tensor(train_df[meta["con_cols"]].to_numpy(np.float32)).clone()

    path = build_cache(core, loader, device, out_dir, topk=50,
                       name=cache_name, tables=(cat, con))
    print(f"cache -> {path}")
    print(f"run dir: {HydraConfig.get().runtime.output_dir}")


if __name__ == "__main__":
    main()
