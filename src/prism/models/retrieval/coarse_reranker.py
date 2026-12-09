"""粗排 + 观测交集精排。"""

from __future__ import annotations

from typing import Sequence

import torch


def coarse_score(q_spec: torch.Tensor, q_img: torch.Tensor,
                 k_spec: torch.Tensor, k_img: torch.Tensor,
                 alpha: torch.Tensor) -> torch.Tensor:
    """α·cos(spec) + (1-α)·cos(img)。q_* (B,D), k_* (B,K,D), alpha (B,)."""
    cos_spec = torch.einsum("bd,bkd->bk", q_spec, k_spec)
    cos_img = torch.einsum("bd,bkd->bk", q_img, k_img)
    return alpha[:, None] * cos_spec + (1 - alpha[:, None]) * cos_img
