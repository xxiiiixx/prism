"""现代 NCA 软邻域重建损失（检索分版本）。

输入:
- sim (B, Q): Query 与候选的余弦相似度，已按 Stage 2 检索口径加权
  sim = α·cos(spec_q, spec_k) + (1-α)·cos(img_q, img_k)
- y_cat (Q, n_cat), y_con (Q, n_con): 候选的表格值
- target_cat (B, n_cat), target_con (B, n_con): Query 真值
- cat_cardinalities: 每列类别基数
- block (B,Q) bool: True 表示该候选不可用（同广告或自身）
- target_mask (B, n_cat+n_con) bool: 只在 True 位置算损失
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F


def soft_nca_loss(sim: torch.Tensor,
                  y_cat: torch.Tensor, y_con: torch.Tensor,
                  target_cat: torch.Tensor, target_con: torch.Tensor,
                  cat_cardinalities: Sequence[int],
                  block: Optional[torch.Tensor] = None,
                  target_mask: Optional[torch.Tensor] = None,
                  tau: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    logits = sim / tau
    if block is not None:
        logits = logits.masked_fill(block, float("-inf"))

    valid = ~torch.isneginf(logits).all(dim=1)
    if not valid.any():
        zero = sim.new_zeros(())
        return zero, zero
    logits = logits[valid]
    target_cat = target_cat[valid]
    target_con = target_con[valid]
    if target_mask is not None:
        target_mask = target_mask[valid]

    p = torch.softmax(logits, dim=1)

    pred_con = p @ y_con
    err = F.huber_loss(pred_con, target_con, reduction="none", delta=1.0)
    if target_mask is not None:
        con_mask = target_mask[:, len(cat_cardinalities):]
        loss_con = (err * con_mask).sum() / con_mask.sum().clamp_min(1)
    else:
        loss_con = err.mean()

    losses = []
    for j, card in enumerate(cat_cardinalities):
        onehot = F.one_hot(y_cat[:, j], num_classes=card).float()
        # fp16 下 1e-8 会被舍入为 0，log(0) = -inf；先转 fp32 再 clamp
        pred_probs = (p @ onehot).float().clamp_min(1e-8)
        per_row = F.nll_loss(pred_probs.log(), target_cat[:, j], reduction="none")
        if target_mask is not None:
            m = target_mask[:, j]
            losses.append((per_row * m).sum() / m.sum().clamp_min(1))
        else:
            losses.append(per_row.mean())
    loss_cat = torch.stack(losses).mean() if losses else sim.new_zeros(())
    return loss_con, loss_cat
