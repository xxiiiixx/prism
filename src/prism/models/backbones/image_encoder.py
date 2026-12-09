"""ResNet-50 视觉编码器。

输入: 图像 (B, 3, H, W)，H/W 需能被 32 整除
输出: pooled (B, 2048) 与 feature_map (B, 2048, H/32, W/32)

迁移自 TIP 的 torchvision_ssl_encoder(resnet50, return_all_feature_maps=True)，
只保留最后一层特征图（PRISM 的视觉差异 Delta I 与检索都用这一层）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ResNet50Encoder(nn.Module):
    """ResNet-50，去掉分类头。

    输入: (B, 3, H, W)
    输出: dict(pooled=(B, 2048), feature_map=(B, 2048, H/32, W/32))
    """

    out_dim = 2048

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        # 步骤树:
        #   1. 取 ImageNet 预训练 ResNet-50（与官方一致的初始化来源）
        #   2. 按 stage 拆开，方便只取最后一层特征图
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = torchvision.models.resnet50(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        # 输入 (B,3,H,W) -> 输出特征图 (B,2048,H/32,W/32) 与池化向量 (B,2048)
        x = self.stem(images)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feature_map = self.layer4(x)
        pooled = F.adaptive_avg_pool2d(feature_map, (1, 1)).flatten(1)
        return {"pooled": pooled, "feature_map": feature_map}
