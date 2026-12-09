"""Stage 1：非对称检索底座预训练（PyTorch Lightning）。

NCA 的邻居打分与 Stage 2 检索一致：α·cos(spec) + (1-α)·cos(image)。
"""

from __future__ import annotations

from typing import Sequence

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from prism.losses.asym_contrastive import asym_itc_loss, asym_tab_loss
from prism.losses.soft_nca_itm import soft_nca_loss
from prism.models.backbones import (
    EMAWrapper,
    ResNet50Encoder,
    TabularTransformerEncoder,
    build_con_embedder,
)
from prism.models.retrieval.memory_queue import MemoryQueue


class MLPProjector(nn.Module):
    """SimCLR 式投影头。"""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Stage1Core(nn.Module):
    def __init__(self, n_cat: int, n_con: int, cat_cardinalities: Sequence[int],
                 d_model: int = 512, projection_dim: int = 128,
                 num_heads: int = 8, num_layers: int = 4,
                 image_dim: int = 2048, pretrained_image: bool = True,
                 con_embedder_kind: str = "plr") -> None:
        super().__init__()
        self.image_encoder = ResNet50Encoder(pretrained=pretrained_image)
        con_embedder = (
            None if con_embedder_kind == "linear"
            else build_con_embedder(con_embedder_kind, n_con, d_model)
        )
        self.tab_encoder = TabularTransformerEncoder(
            n_cat=n_cat, n_con=n_con, cat_cardinalities=list(cat_cardinalities),
            d_model=d_model, num_heads=num_heads, num_layers=num_layers,
            con_embedder=con_embedder,
        )
        self.proj_i = MLPProjector(image_dim, d_model, projection_dim)
        self.proj_t = MLPProjector(d_model, d_model, projection_dim)
        self.proj_spec = MLPProjector(d_model, d_model, projection_dim)

    def forward(self, image: torch.Tensor, x_cat: torch.Tensor,
                x_con: torch.Tensor, mask: torch.Tensor) -> dict:
        img = self.image_encoder(image)
        tab = self.tab_encoder(x_cat, x_con, mask)
        return {
            # 检索用的两路向量，统一归一化，方便直接点积
            "image": F.normalize(self.proj_i(img["pooled"]), dim=-1),
            "tab": self.proj_t(tab[:, 0]),
            "spec": F.normalize(self.proj_spec(tab[:, 0]), dim=-1),
            "pooled": img["pooled"],
        }


class Stage1Module(L.LightningModule):
    def __init__(self, n_cat: int, n_con: int, cat_cardinalities: Sequence[int],
                 d_model: int = 512, projection_dim: int = 128,
                 num_heads: int = 8, num_layers: int = 4,
                 lr: float = 3e-4, weight_decay: float = 1.5e-6,
                 ema_decay: float = 0.995, tau: float = 0.1,
                 nca_weight: float = 0.5, warmup_epochs: int = 5,
                 queue_size: int = 4096, con_embedder_kind: str = "plr",
                 pretrained_image: bool = True) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.core = Stage1Core(
            n_cat, n_con, cat_cardinalities, d_model, projection_dim,
            num_heads, num_layers, pretrained_image=pretrained_image,
            con_embedder_kind=con_embedder_kind,
        )
        self.ema = EMAWrapper(self.core, decay=ema_decay)
        self.queue = MemoryQueue(projection_dim, n_cat, n_con, queue_size)
        self.cat_cardinalities = list(cat_cardinalities)
        self.n_cat = n_cat
        self.tau = tau
        self.nca_weight = nca_weight

    def _encode_query(self, batch: dict) -> dict:
        return self.core(
            batch["view1"], batch["masked_cat"], batch["masked_con"], batch["mask"],
        )

    def _encode_key(self, batch: dict) -> dict:
        mask = torch.zeros_like(batch["mask"])
        with torch.no_grad():
            return self.ema(
                batch["clean_image"], batch["x_cat"], batch["x_con"], mask,
            )

    @staticmethod
    def _entity_block(entity: torch.Tensor) -> torch.Tensor:
        # 同广告的其它样本是假负样本，对角线（自身）保留
        same = entity[:, None] == entity[None, :]
        eye = torch.eye(len(entity), device=entity.device, dtype=torch.bool)
        return same & ~eye

    def _nca_similarity(self, q: dict, k: dict, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """按 Stage 2 口径打分：α·cos(spec) + (1-α)·cos(image)。"""
        device = q["spec"].device
        q_spec, q_img, q_cat, q_con, q_ent = self.queue.get(device=device)
        k_spec = torch.cat([q_spec, k["spec"]], dim=0)
        k_img = torch.cat([q_img, k["image"]], dim=0)
        y_cat = torch.cat([q_cat, batch["x_cat"]], dim=0)
        y_con = torch.cat([q_con, batch["x_con"]], dim=0)
        entity_k = torch.cat([q_ent, batch["entity_id"]], dim=0)

        # r_obs = 非缺失列比例；缺得越多越信图像
        obs_ratio = 1.0 - batch["mask"].float().mean(dim=1)
        sim = (obs_ratio[:, None] * (q["spec"] @ k_spec.t())
               + (1.0 - obs_ratio[:, None]) * (q["image"] @ k_img.t()))
        block = batch["entity_id"][:, None] == entity_k[None, :]
        return sim, block, y_cat, y_con

    def _nca_loss(self, q: dict, k: dict, batch: dict):
        sim, block, y_cat, y_con = self._nca_similarity(q, k, batch)
        return soft_nca_loss(
            sim, y_cat, y_con, batch["x_cat"], batch["x_con"],
            self.cat_cardinalities, block=block,
            target_mask=batch["mask"], tau=self.tau,
        )

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        q = self._encode_query(batch)
        k = self._encode_key(batch)
        block = self._entity_block(batch["entity_id"])

        loss_itc = asym_itc_loss(q["image"], q["tab"], k["image"], k["tab"],
                                 self.tau, block=block)
        loss_tab = asym_tab_loss(q["spec"], k["spec"], self.tau, block=block)
        loss_con, loss_cat = self._nca_loss(q, k, batch)
        loss_nca = loss_con + loss_cat
        total = loss_itc + loss_tab + self.nca_weight * loss_nca

        self.queue.push(k["spec"].detach(), k["image"].detach(),
                        batch["x_cat"], batch["x_con"], batch["entity_id"])
        if getattr(self, "_trainer", None) is not None:
            self.log_dict({
                "train/loss": total, "train/itc": loss_itc,
                "train/tab": loss_tab, "train/nca": loss_nca,
            }, prog_bar=True, batch_size=len(batch["x_cat"]))
        return total

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        self.ema.update(self.core)

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        q = self._encode_query(batch)
        k = self._encode_key(batch)
        block = self._entity_block(batch["entity_id"])
        loss_itc = asym_itc_loss(q["image"], q["tab"], k["image"], k["tab"],
                                 self.tau, block=block)
        loss_con, loss_cat = self._nca_loss(q, k, batch)
        loss_nca = loss_con + loss_cat
        total = loss_itc + self.nca_weight * loss_nca

        # 检索监控：只在当前 batch 内找邻居，排除自身和同广告
        obs_ratio = 1.0 - batch["mask"].float().mean(dim=1)
        sim_batch = (obs_ratio[:, None] * (q["spec"] @ k["spec"].t())
                     + (1.0 - obs_ratio[:, None]) * (q["image"] @ k["image"].t()))
        self_block = batch["entity_id"][:, None] == batch["entity_id"][None, :]
        sim_batch = sim_batch.masked_fill(self_block, float("-inf"))
        kk = min(5, sim_batch.shape[1])
        topk = sim_batch.topk(kk, dim=-1).indices
        neighbor_labels = batch["label"][topk]
        match = neighbor_labels == batch["label"][:, None]
        hit5 = match.any(dim=1).float().mean()
        precision5 = match.float().mean()

        if getattr(self, "_trainer", None) is not None:
            self.log_dict({
                "val/loss": total, "val/itc": loss_itc, "val/nca": loss_nca,
                "val/hit@5": hit5, "val/precision@5": precision5,
            }, prog_bar=True, batch_size=len(batch["x_cat"]))
        return total

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.core.parameters(), lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        total = self._trainer.max_epochs if getattr(self, "_trainer", None) is not None else 100
        warmup = min(self.hparams.warmup_epochs, max(total - 1, 0))
        if warmup > 0:
            warm = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=warmup,
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(total - warmup, 1),
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warm, cosine], milestones=[warmup],
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(total, 1),
            )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
