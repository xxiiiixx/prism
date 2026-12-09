"""EMA 动量教师。

输入: 一个 nn.Module（在线网络）
输出: 参数冻结的副本，每次 update 后按动量向在线网络靠近

用途: Stage 1 的 Key 端锚点，防止 Query 自己追自己导致表征塌缩。
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class EMAWrapper(nn.Module):
    """在线网络的指数滑动平均副本。

    输入: module（在线网络）, decay（动量，默认 0.995）
    输出: forward 返回 EMA 副本在 no_grad 下的结果

    注意:
    - 在线网络只以普通属性保存，不注册为子模块，避免 state_dict 重复；
    - EMA 副本永远 eval()，Lightning 每轮递归 .train() 时会被重写锁回。
    """

    def __init__(self, module: nn.Module, decay: float = 0.995) -> None:
        super().__init__()
        # 步骤树:
        #   1. 用 __dict__ 存在线网络引用，绕过 nn.Module 的自动注册
        #   2. 深拷贝一份参数作为 EMA
        #   3. 冻结 EMA 参数并锁成 eval
        self.__dict__["_online"] = module
        self.ema = copy.deepcopy(module)
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    def train(self, mode: bool = True) -> "EMAWrapper":
        # Lightning 每个 epoch 会调用 model.train(True) 递归所有子模块，
        # 这里强制把 EMA 拉回 eval，避免 Dropout/DropPath 抖动与 BN 统计量被改写
        super().train(mode)
        self.ema.eval()
        return self

    @torch.no_grad()
    def update(self, online: nn.Module | None = None) -> None:
        # theta_ema <- decay * theta_ema + (1 - decay) * theta_online
        online = online if online is not None else self.__dict__["_online"]
        for ema_p, online_p in zip(self.ema.parameters(), online.parameters()):
            ema_p.mul_(self.decay).add_(online_p.detach(), alpha=1.0 - self.decay)
        # BN 的 running stats 直接跟随，不做滑动
        for ema_b, online_b in zip(self.ema.buffers(), online.buffers()):
            ema_b.copy_(online_b)

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        # EMA 分支不接收梯度，输出视为常量锚点
        return self.ema(*args, **kwargs)
