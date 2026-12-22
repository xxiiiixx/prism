"""TIP 图表交互与重建，结构对应 siyi-wind/TIP 的 Transformer.py。"""

import torch
from torch import nn

from prism.models.backbones.tabular_encoder import Block, TabularTransformerEncoder


class TIPInteraction(nn.Module):
    """用表格逐列查询图像区域。

    输入表格 (B,18,D)、图像 (B,2048,H,W)，输出融合表格 (B,18,D)。
      展平图像区域 → 映射到表格维度 → 逐层交互
    """

    def __init__(self, dim: int = 512, layers: int = 4):
        super().__init__()
        self.image_proj = nn.Linear(2048, dim)
        self.image_norm = nn.LayerNorm(dim)
        self.transformer_blocks = nn.ModuleList()
        for _ in range(layers):
            block = Block(dim, is_cross_attention=True, encoder_dim=dim)
            # 原版只有交叉注意力的 Q 投影带偏置，K/V 和自注意力保持无偏置。
            block.cross_attn.q_proj = nn.Linear(dim, dim)
            self.transformer_blocks.append(block)
        self.norm = nn.LayerNorm(dim)
        self.apply(TabularTransformerEncoder._init_weights)

    def forward(self, tab: torch.Tensor, image_map: torch.Tensor) -> torch.Tensor:
        regions = image_map.flatten(2).transpose(1, 2)
        image = self.image_norm(self.image_proj(regions))
        for block in self.transformer_blocks:
            tab = block(tab, encoder_hidden_states=image)
        return self.norm(tab)


class TabularPredictor(nn.Module):
    """去掉 CLS，按列共享预测头。输入融合表格，输出 (B,4,48) 和 (B,13)。"""

    def __init__(self, cat_cards: list[int], dim: int = 512):
        super().__init__()
        self.n_cat = len(cat_cards)
        self.cat_classifier = nn.Linear(dim, sum(cat_cards))
        self.con_regressor = nn.Linear(dim, 1)
        self.apply(TabularTransformerEncoder._init_weights)

    def forward(self, fused: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fields = fused[:, 1:]
        return (self.cat_classifier(fields[:, :self.n_cat]),
                self.con_regressor(fields[:, self.n_cat:]).squeeze(-1))
