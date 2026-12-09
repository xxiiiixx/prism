"""连续特征精细编码（PLE / PLR）。

把"一个共享线性层"替换成数值嵌入：
- LinearConEmbedder: 基线，等价于 TIP 原版 nn.Linear(1, d_model)
- PLREmbedder: 周期嵌入（PLR-lite），无需数据统计
- PLEEmbedder: 分段线性嵌入，需要训练集算好的 bins

三种实现的接口统一为: 输入 (B, n_con) -> 输出 (B, n_con, d_model)。
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
from rtdl_num_embeddings import (
    PeriodicEmbeddings,
    PiecewiseLinearEmbeddings,
    compute_bins,
)


class LinearConEmbedder(nn.Module):
    """共享线性层（基线）。

    输入 (B,n_con) -> 输出 (B,n_con,d_model)
    """

    def __init__(self, n_con: int, d_model: int) -> None:
        super().__init__()
        if n_con <= 0:
            raise ValueError(f"n_con 必须为正，收到 {n_con}")
        self.linear = nn.Linear(1, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.unsqueeze(-1))


class PLREmbedder(nn.Module):
    """周期嵌入（PLR-lite）。

    输入 (B,n_con) -> 输出 (B,n_con,d_model)
    lite=True: 所有特征共享外层线性层，参数更少，来自 TabR/ModernNCA 的用法。
    frequency_init_scale 是 rtdl 强调的重要超参，不要在外层重新初始化覆盖它。
    """

    def __init__(self, n_con: int, d_model: int,
                 n_frequencies: int = 48, frequency_init_scale: float = 0.01) -> None:
        super().__init__()
        if n_con <= 0:
            raise ValueError(f"n_con 必须为正，收到 {n_con}")
        self.impl = PeriodicEmbeddings(
            n_features=n_con,
            d_embedding=d_model,
            n_frequencies=n_frequencies,
            frequency_init_scale=frequency_init_scale,
            activation=True,
            lite=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.impl(x)


class PLEEmbedder(nn.Module):
    """分段线性嵌入（PLE）。

    输入 (B,n_con) -> 输出 (B,n_con,d_model)
    bins: 由 compute_bins_for_tensor 在训练集上算好，长度必须等于 n_con。
    version="B" + activation=False 是 rtdl 当前推荐（TabM 改进版）；
    外层编码器随后会接 LayerNorm，不需要在这里先加 ReLU 截断。
    """

    def __init__(self, bins: List[torch.Tensor], d_model: int,
                 version: str = "B", activation: bool = False) -> None:
        super().__init__()
        if not bins:
            raise ValueError("bins 不能为空")
        self.impl = PiecewiseLinearEmbeddings(
            bins, d_model, activation=activation, version=version
        )
        self.n_con = len(bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.n_con:
            raise ValueError(f"输入有 {x.shape[-1]} 个连续列，但 bins 有 {self.n_con} 个")
        return self.impl(x)


def compute_bins_for_tensor(x: torch.Tensor, n_bins: int = 48) -> List[torch.Tensor]:
    """在训练集上算每个连续列的分箱边界。

    输入 x (N,n_con) -> 输出 list，长度 n_con，全部在 CPU（方便存盘复用）。
    注意:
    - 必须在训练集上算一次并存盘，验证/测试集复用，避免分布泄漏；
    - 输入统一搬到 CPU 再分箱，避免 GPU 输入产生设备不一致的 bins；
    - 常数特征无法分箱，用一个极窄区间覆盖该值，避免 compute_bins 报错。
    """
    if x.ndim != 2:
        raise ValueError(f"期望 (N,n_con)，收到 {tuple(x.shape)}")
    if x.shape[0] < 2:
        raise ValueError("至少需要两行才能分箱")
    if not torch.isfinite(x).all():
        raise ValueError("x 含 NaN/Inf，请先清洗再分箱")

    # 统一 CPU + float32：bins 要落盘，GPU 张量不适合作为持久化结果
    x = x.detach().cpu().float()
    col_min = x.min(dim=0).values
    col_max = x.max(dim=0).values
    is_constant = (col_max - col_min) == 0

    non_const_bins = iter(())
    if (~is_constant).any():
        non_const_bins = iter(compute_bins(x[:, ~is_constant], n_bins=n_bins))

    bins: List[torch.Tensor] = []
    for const, lo in zip(is_constant.tolist(), col_min.tolist()):
        if const:
            # 以数值尺度取相对 epsilon，保证 bin 宽度为正且不溢出
            eps = max(abs(lo), 1.0) * 1e-3
            bins.append(torch.tensor([lo - eps, lo + eps], dtype=torch.float32))
        else:
            bins.append(next(non_const_bins))
    return bins


def build_con_embedder(kind: str, n_con: int, d_model: int, *,
                       bins: Optional[List[torch.Tensor]] = None,
                       n_frequencies: int = 48,
                       frequency_init_scale: float = 0.01,
                       ple_version: str = "B",
                       ple_activation: bool = False) -> nn.Module:
    """按名字构造连续列编码器。

    kind: 'linear' | 'plr' | 'ple'
    """
    kind = kind.lower()
    if kind == "linear":
        return LinearConEmbedder(n_con, d_model)
    if kind == "plr":
        return PLREmbedder(n_con, d_model,
                           n_frequencies=n_frequencies,
                           frequency_init_scale=frequency_init_scale)
    if kind == "ple":
        if bins is None:
            raise ValueError("kind='ple' 时必须提供 bins（训练集上 compute_bins 的结果）")
        if len(bins) != n_con:
            raise ValueError(f"bins 有 {len(bins)} 个，但 n_con={n_con}")
        return PLEEmbedder(bins, d_model, version=ple_version, activation=ple_activation)
    raise ValueError(f"未知 kind: {kind}，可选 'linear' / 'plr' / 'ple'")
