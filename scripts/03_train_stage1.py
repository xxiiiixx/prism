#!/usr/bin/env python
"""Stage 1 训练入口（Hydra）。

用法:
    python scripts/03_train_stage1.py
    python scripts/03_train_stage1.py smoke=true
    python scripts/03_train_stage1.py exp_name=dvm_linear model.con_embedder_kind=linear
"""

from __future__ import annotations

import json
import sys

import torch
from pathlib import Path

import hydra
import lightning as L
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prism.data.datasets import DVMDataset  # noqa: E402
from prism.data.masking import DynamicMasker  # noqa: E402
from prism.models.stage1_module import Stage1Module  # noqa: E402


@hydra.main(version_base=None, config_path="../configs", config_name="stage1")
def main(cfg: DictConfig) -> None:
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    smoke = bool(cfg.smoke)
    data_root = Path(cfg.dataset.root)
    meta = json.loads((data_root / "meta.json").read_text(encoding="utf-8"))

    train_masker = DynamicMasker(seed=cfg.seed) if cfg.dataset.use_dynamic_mask else None
    train_ds = DVMDataset(
        data_root, "train", train=True,
        image_size=cfg.dataset.image_size,
        augmentation_rate=cfg.dataset.augmentation_rate,
        train_masker=train_masker,
    )
    val_masks = torch.load(data_root / "masks" / f"{cfg.dataset.val_mask}.pt").numpy()
    val_ds = DVMDataset(
        data_root, "val", train=False,
        image_size=cfg.dataset.image_size,
        fixed_masks=val_masks,
    )
    common = dict(
        batch_size=cfg.dataset.batch_size,
        # 冒烟时用 0 worker，避免共享内存不足
        num_workers=0 if smoke else cfg.dataset.num_workers,
        pin_memory=True,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    # 验证集单进程，避免 train/val 同时占共享内存
    val_loader = DataLoader(
        val_ds, shuffle=False,
        batch_size=cfg.dataset.batch_size, num_workers=0, pin_memory=True,
    )

    model = Stage1Module(
        n_cat=len(meta["cat_cols"]),
        n_con=len(meta["con_cols"]),
        cat_cardinalities=meta["cat_cardinalities"],
        d_model=cfg.model.d_model,
        projection_dim=cfg.model.projection_dim,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        lr=cfg.model.lr,
        weight_decay=cfg.model.weight_decay,
        ema_decay=cfg.model.ema_decay,
        tau=cfg.model.tau,
        nca_weight=cfg.model.nca_weight,
        warmup_epochs=cfg.model.warmup_epochs,
        queue_size=cfg.model.queue_size,
        con_embedder_kind=cfg.model.con_embedder_kind,
        pretrained_image=cfg.model.pretrained_image,
    )

    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        monitor="val/nca",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    early_stop = EarlyStopping(
        monitor="val/nca",
        mode="min",
        patience=cfg.model.patience,
        min_delta=cfg.model.min_delta,
    )
    trainer = L.Trainer(
        max_epochs=1 if smoke else cfg.trainer.max_epochs,
        limit_train_batches=2 if smoke else 1.0,
        limit_val_batches=1 if smoke else 1.0,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision="32" if smoke else cfg.trainer.precision,
        logger=CSVLogger(save_dir=str(run_dir), name="logs", version=""),
        callbacks=[] if smoke else [checkpoint, early_stop],
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        enable_checkpointing=not smoke,
    )
    resume = cfg.get("resume")
    trainer.fit(model, train_loader, val_loader,
                ckpt_path=resume if resume else None)
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
