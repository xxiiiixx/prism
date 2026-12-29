"""用图像和表格差异校准邻居的连续值和类别概率。"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeltaCalibration(nn.Module):
    """输入查询与邻居的图像/表格差和候选统计特征，输出数值偏移、类别转移方向和比例。"""

    def __init__(self, n_con: int, cat_cards: Sequence[int],
                 hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_con = n_con
        self.cat_cards = list(cat_cards)
        # 候选侧特征：类别分布 + 当前候选 one-hot + 连续归一化 + 连续原值
        tab_dim = 2 * sum(self.cat_cards) + 2 * n_con
        self.mlp = nn.Sequential(
            nn.Linear(256 + tab_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.con_head = nn.Linear(hidden, n_con)
        self.cat_head = nn.Linear(hidden, sum(self.cat_cards))
        self.transfer_head = nn.Linear(hidden, len(self.cat_cards))
        nn.init.zeros_(self.con_head.weight)
        nn.init.zeros_(self.con_head.bias)
        nn.init.zeros_(self.cat_head.weight)
        nn.init.zeros_(self.cat_head.bias)
        # 初始保留 99% 的邻居票，同时给其他类别留出梯度。
        nn.init.zeros_(self.transfer_head.weight)
        nn.init.constant_(self.transfer_head.bias, math.log(0.01 / 0.99))

    def forward(self, image_q: torch.Tensor, image_k: torch.Tensor,
                spec_q: torch.Tensor, spec_k: torch.Tensor,
                tab_feats: torch.Tensor):
        delta_i = image_q[:, None, :] - image_k
        delta_t = spec_q[:, None, :] - spec_k
        h = self.mlp(torch.cat([delta_i, delta_t, tab_feats], dim=-1))

        delta_con = self.con_head(h)
        direction_logits = self.cat_head(h).split(self.cat_cards, dim=-1)
        transfer_ratios = self.transfer_head(h).float().sigmoid()
        return delta_con, direction_logits, transfer_ratios


def build_calib_features(k_cat: torch.Tensor, k_con: torch.Tensor,
                         cat_cards: Sequence[int]) -> torch.Tensor:
    """拼校准器的候选侧特征：类别分布、当前候选 one-hot、连续归一化与原值。

    输入: k_cat (B,K,n_cat)、k_con (B,K,n_con)
    输出: (B,K,2*sum(card)+2*n_con)
    """
    # 步骤树:
    #   1. 候选类别 one-hot，沿 K 求均值得到同一样本的类别分布
    #   2. 连续值沿 K 做 z-score（全同值时为 0），原值一并保留
    #   3. 拼接四块
    onehot = torch.cat([
        F.one_hot(k_cat[:, :, j], card).float()
        for j, card in enumerate(cat_cards)
    ], dim=-1)                                                   # (B,K,sum(card))
    dist = onehot.mean(dim=1, keepdim=True).expand(-1, onehot.shape[1], -1)
    sd, mu = torch.std_mean(k_con, dim=1, keepdim=True, unbiased=False)
    # 全同列直接归零，避免微小的均值舍入误差被分母放大。
    con_norm = torch.where(sd == 0, 0.0, (k_con - mu) / sd.clamp_min(1e-5))
    return torch.cat([dist, onehot, con_norm, k_con], dim=-1)


def apply_calibration(k_con: torch.Tensor, k_cat: torch.Tensor,
                      delta_con: torch.Tensor, direction_logits: Sequence[torch.Tensor],
                      transfer_ratios: torch.Tensor):
    """返回校准后的数值和各类别列的概率，类别概率沿最后一维和为 1。"""
    v_con = k_con + delta_con
    v_probs = []
    for j, logits in enumerate(direction_logits):
        card = logits.shape[-1]
        anchor = F.one_hot(k_cat[:, :, j], num_classes=card).float()
        if card == 1:
            v_probs.append(anchor)
            continue

        # 原类别保留未搬走的票，转出的票只在其他类别之间分配。
        direction = logits.float().masked_fill(anchor.bool(), -torch.inf).softmax(dim=-1)
        ratio = transfer_ratios[..., j:j + 1]
        v_probs.append((1 - ratio) * anchor + ratio * direction)
    return v_con, v_probs


def aggregate(w: torch.Tensor, v_con: torch.Tensor,
              v_probs: Sequence[torch.Tensor], dropout=None):
    """按字段独立加权：权重 (B,k,F) 和入选值 → 连续预测与各列类别概率。"""
    if dropout is not None:
        kept = dropout(w)
        # 某字段的候选全部被丢弃时，仅该字段回退到原权重。
        w = torch.where(kept.any(dim=1, keepdim=True), kept, w)
        w = w / w.sum(dim=1, keepdim=True)
    pred_con = (w[..., len(v_probs):] * v_con).sum(dim=1)
    pred_probs = [(w[..., j:j + 1] * probs).sum(dim=1) for j, probs in enumerate(v_probs)]
    return pred_con, pred_probs
