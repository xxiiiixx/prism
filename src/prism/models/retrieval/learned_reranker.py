"""学习型候选排序：用训练集真值学“哪个候选插补得好”。"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedReranker(nn.Module):
    """每个候选共享 23 维输入，每个字段单独预测质量分。"""

    def __init__(self, n_fields: int, in_dim: int = 23, hidden: int = 128,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_fields),
        )
        # 末层零初始化，让精排从当前查询的粗排顺序开始学习。
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats (B, K, D) -> scores (B, K, 字段数)，类别在前、连续在后。

        残差式：score = 标准化(coarse) + MLP(feats)。
        coarse 沿 K 维做 z-score，和标准化后的 target 同尺度。
        """
        # feats[..., 0] 已是 z-score 过的 coarse
        return feats[..., :1] + self.mlp(feats)


def build_features(q_spec: torch.Tensor, q_img: torch.Tensor,
                   q_tab: torch.Tensor, mask: torch.Tensor,
                   k_spec: torch.Tensor, k_img: torch.Tensor,
                   k_tab: torch.Tensor, k_mask: torch.Tensor,
                   alpha: torch.Tensor, coarse_raw: torch.Tensor, cat_cards=None,
                   n_cat: int = 0) -> torch.Tensor:
    """拼每个 Query-候选对的 23 维特征。

    q_* (B,D)/(B,17)，k_* (B,K,D)/(B,K,17)，返回 (B,K,23)。
    """
    cos_spec = torch.einsum("bd,bkd->bk", q_spec, k_spec)
    cos_img = torch.einsum("bd,bkd->bk", q_img, k_img)

    # 复用入选候选的动态粗排分，每条查询沿 K 维单独标准化。
    c_mean = coarse_raw.mean(dim=1, keepdim=True)
    c_std = coarse_raw.std(dim=1, keepdim=True, unbiased=coarse_raw.size(1) > 1).clamp_min(1e-6)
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


@torch.no_grad()
def candidate_error(v_con: torch.Tensor, v_probs: Sequence[torch.Tensor],
                    truth_cat: torch.Tensor, truth_con: torch.Tensor) -> torch.Tensor:
    """校准值与真值 → 每个候选的逐列误差 (B,K,F)，顺序与缺失掩码一致。"""
    errors = []
    for j, probs in enumerate(v_probs):
        target = truth_cat[:, j, None, None].expand(-1, probs.shape[1], 1)
        true_prob = probs.gather(-1, target).float()
        errors.append(-true_prob.clamp_min(1e-8).log())
    target_con = truth_con[:, None, :].expand_as(v_con)
    errors.append(F.huber_loss(v_con, target_con, reduction="none", delta=1.0))
    return torch.cat(errors, dim=-1)


def field_rerank_loss(scores: torch.Tensor, error: torch.Tensor,
                      mask: torch.Tensor, n_cat: int) -> torch.Tensor:
    """候选分数和误差 (B,K,F)、缺失掩码 (B,F) → 逐字段精排损失。

    每条查询沿候选维标准化 → 排除可见和全同误差列 → 分类型平均。
    """
    error = error.detach().float()
    std, mean = torch.std_mean(error, dim=1, keepdim=True, unbiased=error.size(1) > 1)
    target = (mean - error) / std.clamp_min(1e-6)
    valid = mask & (std.squeeze(1) > 0)
    field_loss = (scores - target).square().mean(dim=1)

    def average(columns: slice) -> torch.Tensor:
        keep = valid[:, columns]
        return field_loss[:, columns].masked_fill(~keep, 0).sum() / keep.sum().clamp_min(1)

    return average(slice(n_cat, None)) + 0.2 * average(slice(n_cat))
