"""Stage 2：检索 + ΔI/ΔT 校准 + 聚合（只训练 DeltaCalibration）。"""

from __future__ import annotations

from typing import Sequence

import lightning as L
import torch
import torch.nn.functional as F

from prism.models.fusion.delta_calibration import (
    DeltaCalibration,
    aggregate,
    apply_calibration,
    build_calib_features,
)
from prism.models.retrieval.learned_reranker import (
    LearnedReranker, build_features, candidate_error,
)
from prism.models.retrieval.index_manager import CacheIndex
from prism.models.stage1_module import Stage1Module


class Stage2Module(L.LightningModule):
    def __init__(self, n_cat: int, n_con: int, cat_cards: Sequence[int],
                 stage1_ckpt: str | None = None, core: torch.nn.Module | None = None,
                 cache_path: str | None = None, topk: int = 50, k: int = 5,
                 tau: float = 0.1, lr: float = 1e-3, dropout: float = 0.1,
                 warmup_epochs: int = 5, rerank_weight: float = 0.5) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["core"])
        if core is None:
            core = Stage1Module.load_from_checkpoint(stage1_ckpt, map_location="cpu").core
        self.core = core
        for p in self.core.parameters():
            p.requires_grad = False
        self.core.eval()

        self.index = CacheIndex(cache_path, load_pooled=False) if cache_path else None
        self.calib = DeltaCalibration(n_con, cat_cards, dropout=dropout)
        self.reranker = LearnedReranker(in_dim=23, dropout=dropout)
        self.n_cat, self.n_con = n_cat, n_con
        self.cat_cards = list(cat_cards)
        self.drop = torch.nn.Dropout(dropout)

    def _encode_query(self, batch: dict):
        self.core.eval()
        with torch.no_grad():
            img = self.core.image_encoder(batch["clean_image"])
            tab = self.core.tab_encoder(batch["masked_cat"], batch["masked_con"], batch["mask"])
            image_q = F.normalize(self.core.proj_i(img["pooled"]), dim=-1)
            spec_q = F.normalize(self.core.proj_spec(tab[:, 0]), dim=-1)
        return image_q, spec_q

    def _ensure_index_device(self, device: torch.device) -> None:
        if self.index.spec.device == device:
            return
        for name in ("spec", "image", "cat", "con", "entity"):
            t = getattr(self.index, name)
            if t is not None:
                setattr(self.index, name, t.to(device))
        self.index.device = device

    def _retrieve(self, image_q: torch.Tensor, spec_q: torch.Tensor, batch: dict):
        """返回 Top-K 的缓存下标与检索权重（训练/验证统一在线粗排）。"""
        self._ensure_index_device(spec_q.device)
        mask = batch["mask"]
        alpha = 1.0 - mask.float().mean(dim=1)
        q_tab = torch.cat([batch["masked_cat"].float(), batch["masked_con"]], dim=-1)

        topk = self.hparams.topk
        if topk > self.index.spec.shape[0] - 1:
            raise ValueError(f"stage2.topk={topk}，Support 索引只有 {self.index.spec.shape[0]} 条")

        # 与 Stage 1 一致：α·cos(spec) + (1-α)·cos(image)，并屏蔽同 entity
        sim = (alpha[:, None] * (spec_q @ self.index.spec.t())
               + (1.0 - alpha[:, None]) * (image_q @ self.index.image.t()))
        block = batch["entity_id"][:, None] == self.index.entity[None, :]
        sim = sim.masked_fill(block, float("-inf"))
        coarse_raw, cand = sim.topk(topk, dim=-1)

        k_spec = self.index.spec[cand]
        k_img = self.index.image[cand]
        k_tab = torch.cat([self.index.cat[cand].float(), self.index.con[cand]], dim=-1)
        k_mask = torch.zeros_like(k_tab, dtype=torch.bool)

        feats = build_features(spec_q, image_q, q_tab, mask,
                               k_spec, k_img, k_tab, k_mask, alpha, coarse_raw,
                               cat_cards=self.cat_cards, n_cat=self.n_cat)
        scores = self.reranker(feats)                     # (B,K)

        k = min(self.hparams.k, scores.shape[1])
        top_local = scores.topk(k, dim=-1).indices        # 候选内 0..K-1
        w = F.softmax(scores.gather(1, top_local) / self.hparams.tau, dim=-1)
        return w, scores, cand, top_local

    def _impute(self, batch: dict):
        image_q, spec_q = self._encode_query(batch)
        w, scores, cand, top_local = self._retrieve(image_q, spec_q, batch)

        # 对全部候选做校准（reranker 的软监督也用它）
        tab_feats = build_calib_features(
            self.index.cat[cand], self.index.con[cand], self.cat_cards)
        delta_con, directions, ratios = self.calib(
            image_q, self.index.image[cand], spec_q, self.index.spec[cand], tab_feats)
        v_con_all, v_probs_all = apply_calibration(
            self.index.con[cand], self.index.cat[cand], delta_con, directions, ratios)

        # reranker 监督：各候选的软误差
        err = candidate_error(
            v_con_all, v_probs_all, batch["x_cat"], batch["x_con"],
            batch["mask"], self.n_cat,
        )
        target = err.detach()
        target = -(target - target.mean(dim=1, keepdim=True)) / target.std(dim=1, keepdim=True).clamp_min(1e-6)
        rerank_loss = F.mse_loss(scores, target)

        # 主输出：取 top5
        idx = top_local[..., None]
        v_con = v_con_all.gather(1, idx.expand(-1, -1, self.n_con))
        v_probs = [p.gather(1, idx.expand(-1, -1, p.shape[-1])) for p in v_probs_all]
        pred_con, pred_probs = aggregate(w, v_con, v_probs, dropout=self.drop)
        return pred_con, pred_probs, rerank_loss

    def _count_correct_categories(self, pred_probs: Sequence[torch.Tensor],
                                  truth: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        count = truth.new_zeros(())
        for j, probs in enumerate(pred_probs):
            correct = probs.argmax(dim=-1) == truth[:, j]
            count += (correct & mask[:, j]).sum()
        return count

    def _loss(self, batch: dict, tag: str):
        pred_con, pred_probs, rerank_loss = self._impute(batch)
        mask = batch["mask"]

        con_mask = mask[:, self.n_cat:]
        err = F.huber_loss(pred_con, batch["x_con"], reduction="none", delta=1.0)
        loss_con = (err * con_mask).sum() / con_mask.sum().clamp_min(1)

        cat_mask = mask[:, :self.n_cat]
        cat_loss_sum = pred_con.new_zeros(())
        for j, probs in enumerate(pred_probs):
            missing = cat_mask[:, j]
            # 聚合结果已是概率，直接计算真值类别的负对数似然。
            log_probs = probs[missing].float().clamp_min(1e-8).log()
            cat_loss_sum = cat_loss_sum + F.nll_loss(
                log_probs, batch["x_cat"][missing, j], reduction="sum",
            )
        loss_cat = cat_loss_sum / cat_mask.sum().clamp_min(1)
        loss = loss_con + 0.2 * loss_cat + self.hparams.rerank_weight * rerank_loss

        if getattr(self, "_trainer", None) is not None:
            metrics = {
                f"{tag}/loss": loss, f"{tag}/con": loss_con, f"{tag}/cat": loss_cat,
                f"{tag}/rerank": rerank_loss,
            }
            if tag == "train":
                with torch.no_grad():
                    err = (pred_con - batch["x_con"]) ** 2
                    rmse = torch.sqrt(err[con_mask].mean()) if con_mask.any() else pred_con.new_zeros(())
                    correct = self._count_correct_categories(pred_probs, batch["x_cat"], cat_mask)
                    acc = correct.float() / cat_mask.sum().clamp_min(1)
                metrics.update({"train/rmse": rmse, "train/acc": acc})
            self.log_dict(metrics, prog_bar=True, batch_size=len(batch["x_cat"]))
        return loss, pred_con, pred_probs

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss, _, _ = self._loss(batch, "train")
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_sq_error = torch.zeros((), dtype=torch.float64, device=self.device)
        self._val_con_count = torch.zeros((), dtype=torch.long, device=self.device)
        self._val_cat_count = torch.zeros((), dtype=torch.long, device=self.device)
        self._val_cat_correct = torch.zeros_like(self._val_cat_count)

    @torch.no_grad()
    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss, pred_con, pred_probs = self._loss(batch, "val")
        cat_mask = batch["mask"][:, :self.n_cat]
        con_mask = batch["mask"][:, self.n_cat:]

        diff = pred_con.double() - batch["x_con"].double()
        self._val_sq_error += diff.masked_fill(~con_mask, 0).square().sum()
        self._val_con_count += con_mask.sum()
        self._val_cat_count += cat_mask.sum()
        self._val_cat_correct += self._count_correct_categories(pred_probs, batch["x_cat"], cat_mask)
        return loss

    def on_validation_epoch_end(self) -> None:
        # 没有可计分的缺失位置时返回 NaN。
        rmse = (self._val_sq_error / self._val_con_count).sqrt()
        acc = self._val_cat_correct.double() / self._val_cat_count
        self.log_dict({"val/rmse": rmse, "val/acc": acc}, prog_bar=True, on_epoch=True)

    def configure_optimizers(self):
        params = list(self.calib.parameters()) + list(self.reranker.parameters())
        opt = torch.optim.AdamW(params, lr=self.hparams.lr)
        total = self._trainer.max_epochs if getattr(self, "_trainer", None) is not None else 100
        warmup = min(self.hparams.warmup_epochs, max(total - 1, 0))
        if warmup > 0:
            warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warmup)
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total - warmup, 1))
            sched = torch.optim.lr_scheduler.SequentialLR(
                opt, schedulers=[warm, cosine], milestones=[warmup])
        else:
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total, 1))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}
