"""学习型候选排序：用训练集真值学“哪个候选插补得好”。"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedReranker(nn.Module):
    """输入每个候选的 23 维特征，输出一个质量分数（越高越好）。"""

    def __init__(self, in_dim: int = 23, hidden: int = 128,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        # 末层零初始化：初始 score = coarse，排序等于 Stage 1 的 Top-5
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats (B, K, D) -> scores (B, K)。

        残差式：score = 标准化(coarse) + MLP(feats)。
        coarse 沿 K 维做 z-score，和标准化后的 target 同尺度。
        """
        # feats[..., 0] 已是 z-score 过的 coarse
        return feats[..., 0] + self.mlp(feats).squeeze(-1)


def build_features(q_spec: torch.Tensor, q_img: torch.Tensor,
                   q_tab: torch.Tensor, mask: torch.Tensor,
                   k_spec: torch.Tensor, k_img: torch.Tensor,
                   k_tab: torch.Tensor, k_mask: torch.Tensor,
                   alpha: torch.Tensor, cat_cards=None,
                   n_cat: int = 0) -> torch.Tensor:
    """拼每个 Query-候选对的 23 维特征。

    q_* (B,D)/(B,17)，k_* (B,K,D)/(B,K,17)，返回 (B,K,23)。
    """
    cos_spec = torch.einsum("bd,bkd->bk", q_spec, k_spec)
    cos_img = torch.einsum("bd,bkd->bk", q_img, k_img)

    # coarse 沿 K 维 z-score，和标准化后的 target 同尺度
    coarse_raw = 0.5 * cos_spec + 0.5 * cos_img
    c_mean = coarse_raw.mean(dim=1, keepdim=True)
    c_std = coarse_raw.std(dim=1, keepdim=True).clamp_min(1e-6)
    coarse = (coarse_raw - c_mean) / c_std

    obs = (~mask[:, None, :]) & (~k_mask)
    diff = (q_tab[:, None, :] - k_tab) * obs

    # 类别列除以 card-1，映射到 [0,1]
    if cat_cards is not None:
        diff = diff.clone()
        for j in range(n_cat):
            diff[..., j] = diff[..., j] / max(cat_cards[j] - 1, 1)

    fine = -(diff ** 2).sum(-1) / obs.sum(-1).clamp_min(1)
    n_obs = obs.sum(-1).float() / q_tab.shape[-1]

    base = torch.stack(
        [coarse, cos_spec, cos_img, fine, n_obs,
         alpha[:, None].expand_as(coarse)],
        dim=-1,
    )                                            # (B,K,6)
    return torch.cat([base, diff], dim=-1)       # (B,K,23)


def candidate_error(v_con: torch.Tensor, v_probs: Sequence[torch.Tensor],
                    truth_cat: torch.Tensor, truth_con: torch.Tensor,
                    mask: torch.Tensor, n_cat: int) -> torch.Tensor:
    """输入各候选校准后的数值 (B,K,n_con) 和逐列概率 (B,K,card)，返回误差 (B,K)。"""
    con_mask = mask[:, n_cat:].float()
    target_con = truth_con[:, None, :].expand_as(v_con)
    err_con = F.huber_loss(v_con, target_con, reduction="none", delta=1.0)
    err_con = (err_con * con_mask[:, None, :]).sum(-1) / con_mask.sum(-1, keepdim=True).clamp_min(1)

    err_cat = v_con.new_zeros(v_con.shape[:2])
    for j, probs in enumerate(v_probs):
        target = truth_cat[:, j, None, None].expand(-1, probs.shape[1], 1)
        true_prob = probs.gather(-1, target).squeeze(-1)
        nll = -true_prob.float().clamp_min(1e-8).log()
        err_cat = err_cat + nll * mask[:, j, None]
    err_cat = err_cat / mask[:, :n_cat].float().sum(-1, keepdim=True).clamp_min(1)
    return err_con + 0.2 * err_cat
