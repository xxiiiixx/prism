"""表格 Transformer 编码器（迁移自 TIP）。

输入: 类别列 x_cat (B, n_cat)、连续列 x_con (B, n_con)、缺失掩码 mask (B, n_cat+n_con)
输出: token 序列 (B, 1+n_cat+n_con, d_model)，第 0 位是 [CLS]

约定: mask 为 True 的位置表示该列缺失。缺失列会被替换成 [MSK] 向量，
并且不能作为 key 被其它列看到；它自己仍能看到已观测列。

默认超参对齐官方 DVM 配置: d_model=512, num_heads=8, num_layers=4,
embedding_dropout=0.0, drop_rate=0.0, drop_path=0.0。
来源: siyi-wind/TIP 的 models/Tip_utils/Transformer.py。
与官方的逐项差异见 docs/T0.2_DIFF.md。
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from prism.models.backbones.num_embeddings import LinearConEmbedder


class DropPath(nn.Module):
    """随机深度：训练时按概率整条丢弃残差分支，推理时直通。"""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入任意形状 -> 输出同形状；按 batch 维整条置零并缩放
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x.div(keep) * mask


class Mlp(nn.Module):
    """两层前馈：Linear -> GELU -> Dropout -> Linear -> Dropout。"""

    def __init__(self, in_features: int, hidden_features: int, out_features: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class Attention(nn.Module):
    """多头自注意力，可加一个 (B,1,N,N) 的加法掩码。"""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False,
                 qk_scale: Optional[float] = None, attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 输入 (B,N,C) -> 输出 (B,N,C)
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn + mask
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return self.proj_drop(x)


class CrossAttention(nn.Module):
    """查询序列对另一组 key/value 做注意力。

    输入 q (B,Nq,q_dim)、k (B,Nk,k_dim) -> 输出 (B,Nq,q_dim)
    说明: k/v 投影到 q_dim，保证结果能和 q 直接残差相加。
    """

    def __init__(self, q_dim: int, k_dim: int, num_heads: int = 8, qkv_bias: bool = False,
                 qk_scale: Optional[float] = None, attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        if q_dim % num_heads != 0:
            raise ValueError(f"q_dim {q_dim} 不能被 num_heads {num_heads} 整除")
        self.num_heads = num_heads
        self.q_dim = q_dim
        head_dim = q_dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.q_proj = nn.Linear(q_dim, q_dim, bias=qkv_bias)
        self.kv_proj = nn.Linear(k_dim, q_dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(q_dim, q_dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # 输入 q (B,Nq,q_dim)、k (B,Nk,k_dim) -> 输出 (B,Nq,q_dim)
        B, N_k, _ = k.shape
        _, N_q, _ = q.shape
        head_dim = self.q_dim // self.num_heads
        kv = self.kv_proj(k).reshape(B, N_k, 2, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        k_, v = kv[0], kv[1]
        q_ = self.q_proj(q).reshape(B, N_q, self.num_heads, head_dim).permute(0, 2, 1, 3)
        attn = (q_ @ k_.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N_q, self.q_dim)
        out = self.proj(out)
        return self.proj_drop(out)


class Block(nn.Module):
    """Pre-LN Transformer 块：自注意力 + 可选交叉注意力 + 前馈。"""

    def __init__(self, dim: int, num_heads: int = 8, is_cross_attention: bool = False,
                 encoder_dim: Optional[int] = None, mlp_ratio: float = 4.0, qkv_bias: bool = False,
                 qk_scale: Optional[float] = None, drop: float = 0.0, attn_drop: float = 0.0,
                 drop_path: float = 0.0) -> None:
        super().__init__()
        self.is_cross_attention = is_cross_attention
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        if is_cross_attention:
            if encoder_dim is None:
                raise ValueError("交叉注意力需要 encoder_dim")
            self.cross_attn = CrossAttention(q_dim=dim, k_dim=encoder_dim, num_heads=num_heads,
                                             qkv_bias=qkv_bias, qk_scale=qk_scale,
                                             attn_drop=attn_drop, proj_drop=drop)
            self.cross_norm = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), out_features=dim, drop=drop)

    def forward(self, x: torch.Tensor, encoder_hidden_states: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 输入 (B,N,C) -> 输出 (B,N,C)
        x = x + self.drop_path(self.attn(self.norm1(x), mask=mask))
        if self.is_cross_attention:
            if encoder_hidden_states is None:
                raise ValueError("交叉注意力块需要 encoder_hidden_states")
            x = x + self.drop_path(self.cross_attn(self.cross_norm(x), encoder_hidden_states))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class TabularTransformerEncoder(nn.Module):
    """表格列 token 编码器。

    输入: x_cat (B,n_cat) 整数列、x_con (B,n_con) 连续列、mask (B,n_cat+n_con) 布尔
    输出: (B, 1+n_cat+n_con, d_model)

    con_embedder: 连续列编码器插槽。
        默认 Linear(1 -> d_model)，输入需 unsqueeze 成 (B,n_con,1)；
        传入自定义模块时按 (B,n_con) 直接调用（T0.3 的 PLE/PLR 走这条）。
    """

    def __init__(self, n_cat: int, n_con: int, cat_cardinalities: List[int],
                 d_model: int = 512, num_heads: int = 8, num_layers: int = 4,
                 embedding_dropout: float = 0.0, drop_rate: float = 0.0,
                 drop_path: float = 0.0, con_embedder: Optional[nn.Module] = None) -> None:
        super().__init__()
        # 步骤树:
        #   1. 检查维度与类别基数是否匹配
        #   2. 类别列做 offset 嵌入，连续列走可替换的编码器
        #   3. [CLS] 与 [MSK] 作为可学习向量
        #   4. 列名位置嵌入 + LayerNorm
        if len(cat_cardinalities) != n_cat:
            raise ValueError(f"cat_cardinalities 长度 {len(cat_cardinalities)} != n_cat {n_cat}")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model {d_model} 不能被 num_heads {num_heads} 整除")

        self.n_cat = n_cat
        self.n_con = n_con
        self.d_model = d_model
        self.num_unique_cat = sum(cat_cardinalities)

        if n_cat > 0:
            cat_offsets = torch.tensor([0] + cat_cardinalities[:-1]).cumsum(0)
        else:
            # 纯连续表格: 空偏移，避免 arange 出 1 维
            cat_offsets = torch.zeros(0, dtype=torch.long)
        self.register_buffer("cat_offsets", cat_offsets, persistent=False)
        self.cat_embedding = nn.Embedding(max(self.num_unique_cat, 1), d_model)


        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        pos_ids = torch.arange(n_cat + n_con + 1).expand(1, -1)
        self.register_buffer("pos_ids", pos_ids, persistent=False)
        self.column_embedding = nn.Embedding(n_cat + n_con + 1, d_model)

        self.norm = nn.LayerNorm(d_model)
        # 与官方一致: embedding 后的 dropout 与 Block 内 dropout 是两个独立参数
        self.embedding_dropout = embedding_dropout
        self.drop = nn.Dropout(embedding_dropout) if embedding_dropout > 0.0 else nn.Identity()
        self.blocks = nn.ModuleList([
            Block(d_model, num_heads=num_heads, drop=drop_rate, drop_path=drop_path)
            for _ in range(num_layers)
        ])

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        # 先初始化 Transformer 自身；con_embedder 在之后构造，
        # 避免 self.apply 覆盖 rtdl 的 PLR/PLE 专用初始化
        self.apply(self._init_weights)

        # 连续列编码插槽: 默认线性基线，可换成 PLR/PLE（统一接口 (B,n_con)->(B,n_con,d)）
        self.con_embedder = con_embedder if con_embedder is not None else LinearConEmbedder(n_con, d_model)
        if con_embedder is None:
            # 线性基线保持官方 normal(0,0.02) 初始化；PLR/PLE 保留 rtdl 原生初始化
            self.con_embedder.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # 与官方一致：Linear/Embedding 用 N(0,0.02)，LayerNorm 用 1/0
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _embed(self, x_cat: torch.Tensor, x_con: torch.Tensor,
               mask: Optional[torch.Tensor]) -> torch.Tensor:
        # 输入三列张量 -> 输出 (B,1+N,D) 的 token 序列
        cat_x = self.cat_embedding(x_cat.long() + self.cat_offsets)
        con_x = self.con_embedder(x_con)
        x = torch.cat([cat_x, con_x], dim=1)
        if mask is not None:
            # 缺失列换成可学习的 [MSK] 向量，避免原始数值泄漏
            m = mask.bool().unsqueeze(-1)
            x = torch.where(m, self.mask_token.expand_as(x), x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.column_embedding(self.pos_ids)
        return self.drop(self.norm(x))

    def _attn_bias(self, mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # 输入 mask (B,N) True=缺失 -> 输出 (B,1,N+1,N+1) 加法偏置
        # 规则: 缺失列不能当 key，但自己看自己不受限
        # 用 finfo.min 而不是 -1e9: fp16 的最小有限值是 -65504，-1e9 会直接溢出
        B, N = mask.shape
        full = torch.cat([
            torch.zeros(B, 1, dtype=torch.bool, device=mask.device),
            mask.bool(),
        ], dim=1)
        bias = full[:, None, :].expand(-1, N + 1, -1)
        eye = torch.eye(N + 1, dtype=torch.bool, device=mask.device)
        bias = bias & ~eye
        neg = torch.finfo(dtype).min
        return torch.where(bias, torch.full((), neg, dtype=dtype, device=mask.device),
                           torch.zeros((), dtype=dtype, device=mask.device)).unsqueeze(1)

    def forward(self, x_cat: torch.Tensor, x_con: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 输入 (B,n_cat)/(B,n_con)/(B,N) -> 输出 (B,1+N,D)
        x = self._embed(x_cat, x_con, mask)
        attn_bias = self._attn_bias(mask, x.dtype) if mask is not None else None
        for block in self.blocks:
            x = block(x, mask=attn_bias)
        return x
