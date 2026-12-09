"""非对称 InfoNCE：L_asym-itc 与 L_asym-tab。

输入都是投影头输出（B, D）；内部先 L2 归一化再算余弦相似度。
block (B,B) bool 用于屏蔽同 entity_id 的假负样本（对角线保持可见）。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def _norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def asym_itc_loss(q_img: torch.Tensor, q_tab: torch.Tensor,
                  k_img: torch.Tensor, k_tab: torch.Tensor,
                  tau: float = 0.1,
                  block: Optional[torch.Tensor] = None) -> torch.Tensor:
    """图↔表双向对比；block 里的位置（同实体非自身）视为假负样本。"""
    batch = q_img.shape[0]
    labels = torch.arange(batch, device=q_img.device)
    logits_1 = _norm(q_img) @ _norm(k_tab).t() / tau
    logits_2 = _norm(q_tab) @ _norm(k_img).t() / tau
    if block is not None:
        logits_1 = logits_1.masked_fill(block, float("-inf"))
        logits_2 = logits_2.masked_fill(block, float("-inf"))
    return 0.5 * (F.cross_entropy(logits_1, labels) + F.cross_entropy(logits_2, labels))


def asym_tab_loss(q_spec: torch.Tensor, k_spec: torch.Tensor,
                  tau: float = 0.1,
                  block: Optional[torch.Tensor] = None) -> torch.Tensor:
    """表↔表对比；同样屏蔽同实体的假负样本。"""
    batch = q_spec.shape[0]
    labels = torch.arange(batch, device=q_spec.device)
    logits = _norm(q_spec) @ _norm(k_spec).t() / tau
    if block is not None:
        logits = logits.masked_fill(block, float("-inf"))
    return F.cross_entropy(logits, labels)
