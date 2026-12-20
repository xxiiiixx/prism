#!/usr/bin/env python
"""Stage 2 训练：冻结 Stage 1，只训练 DeltaCalibration。

用法:
    python scripts/06_train_stage2.py
    python scripts/06_train_stage2.py stage2.max_epochs=30
"""

from __future__ import annotations

import os
import tempfile

# 根分区与 /dev/shm 都满，强制 DataLoader 临时文件写到 /backup01
os.environ["TMPDIR"] = "/backup01/caiwang/tmp"
tempfile.tempdir = "/backup01/caiwang/tmp"

import json
import sys
from pathlib import Path

import hydra
import lightning as L
import numpy as np
import torch
import torch.multiprocessing as mp
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig
from torch.utils.data import DataLoader, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prism.data.datasets import DVMDataset  # noqa: E402
from prism.data.masking import DynamicMasker  # noqa: E402
from prism.models.stage2_module import Stage2Module  # noqa: E402

# /dev/shm 容量有限，改用文件系统共享，避免 DataLoader worker 分配失败
mp.set_sharing_strategy("file_system")


def torch_load(path):
    """读 .pt 掩码文件（存的是 bool tensor），转成 numpy 供索引。"""
    return torch.load(path).numpy()


def seed_train_masker(_worker_id: int) -> None:
    # worker 复制 Dataset 时也会复制 NumPy Generator 的状态。
    worker = get_worker_info()
    worker.dataset.train_masker.rng = np.random.default_rng(worker.seed)


@hydra.main(version_base=None, config_path="../configs", config_name="stage2")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    run_dir = Path(hydra_cfg.runtime.output_dir)
    smoke = bool(cfg.get("smoke", False))
    data_root = Path(cfg.dataset.root)
    meta = json.loads((data_root / "meta.json").read_text(encoding="utf-8"))

    train_ds = DVMDataset(
        data_root, "train", train=True,
        image_size=cfg.dataset.image_size,
        train_masker=DynamicMasker(seed=cfg.seed),
    )
    val_masks = torch_load(data_root / "masks" / f"{cfg.dataset.val_mask}.pt")
    val_ds = DVMDataset(
        data_root, "val", train=False,
        image_size=cfg.dataset.image_size,
        fixed_masks=val_masks,
    )

    common = dict(batch_size=cfg.dataset.batch_size,
                  num_workers=cfg.dataset.num_workers, pin_memory=True)
    train_loader = DataLoader(
        train_ds, shuffle=True, drop_last=True, **common,
        generator=torch.Generator().manual_seed(cfg.seed),
        worker_init_fn=seed_train_masker,
    )
    # 验证集单进程，避免 train/val 同时占共享内存
    val_loader = DataLoader(val_ds, shuffle=False,
                            batch_size=cfg.dataset.batch_size,
                            num_workers=0, pin_memory=True)

    cache_path = Path(cfg.root) / "data" / "dvm" / "cache" / f"{cfg.get('support_cache_name') or cfg.cache_name}.pt"
    model = Stage2Module(
        n_cat=len(meta["cat_cols"]),
        n_con=len(meta["con_cols"]),
        cat_cards=meta["cat_cardinalities"],
        stage1_ckpt=cfg.stage1_ckpt,
        cache_path=str(cache_path),
        topk=cfg.stage2.topk,
        k=cfg.stage2.k,
        tau=cfg.stage2.tau,
        lr=cfg.stage2.lr,
        dropout=cfg.stage2.dropout,
        warmup_epochs=cfg.stage2.warmup_epochs,
        rerank_weight=cfg.stage2.rerank_weight,
    )

    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    early = EarlyStopping(monitor="val/loss", mode="min", patience=cfg.stage2.patience)
    trainer = L.Trainer(
        max_epochs=1 if smoke else cfg.stage2.max_epochs,
        limit_train_batches=2 if smoke else 1.0,
        limit_val_batches=1 if smoke else (
            1.0 if cfg.stage2.val_batches is None else cfg.stage2.val_batches
        ),
        accelerator="gpu",
        devices=1,
        precision=cfg.trainer.precision,
        logger=CSVLogger(save_dir=str(run_dir), name="logs", version=""),
        callbacks=[] if smoke else [checkpoint, early],
        log_every_n_steps=50,
        enable_checkpointing=not smoke,
    )
    trainer.fit(model, train_loader, val_loader)
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
