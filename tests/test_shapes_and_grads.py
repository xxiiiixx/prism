"""T0.2 验收：形状、掩码隔离、梯度、EMA、fp16、交叉注意力、默认超参。"""

import torch
import torch.nn as nn

from prism.models.backbones import EMAWrapper, ResNet50Encoder, TabularTransformerEncoder
from prism.models.backbones.tabular_encoder import Block, CrossAttention

N_CAT = 4
N_CON = 13
CARD = [8, 5, 3, 12]
D_MODEL = 64


def build_encoder() -> TabularTransformerEncoder:
    # 测试用小模型，显式传参，不依赖默认值
    return TabularTransformerEncoder(
        n_cat=N_CAT,
        n_con=N_CON,
        cat_cardinalities=CARD,
        d_model=D_MODEL,
        num_heads=4,
        num_layers=2,
        embedding_dropout=0.0,
        drop_rate=0.0,
    )


def make_batch(batch_size: int = 4, seed: int = 0):
    # 固定随机种子，保证测试可复现
    g = torch.Generator().manual_seed(seed)
    x_cat = torch.stack(
        [torch.randint(0, c, (batch_size,), generator=g) for c in CARD], dim=1
    )
    x_con = torch.randn(batch_size, N_CON, generator=g)
    mask = torch.zeros(batch_size, N_CAT + N_CON, dtype=torch.bool)
    return x_cat, x_con, mask


def test_tabular_shapes():
    # 输入 (4,4)/(4,13) -> 输出 (4,18,64)
    enc = build_encoder()
    x_cat, x_con, mask = make_batch()
    out = enc(x_cat, x_con, mask)
    assert out.shape == (4, 1 + N_CAT + N_CON, D_MODEL)


def test_defaults_match_official_dvm():
    # 默认值必须等于官方 DVM 配置，避免"测试用小的、复现忘了改"
    enc = TabularTransformerEncoder(n_cat=2, n_con=2, cat_cardinalities=[4, 3])
    assert enc.d_model == 512
    assert len(enc.blocks) == 4
    assert enc.blocks[0].attn.num_heads == 8
    assert isinstance(enc.drop, nn.Identity)
    assert enc.blocks[0].mlp.drop.p == 0.0


def test_mask_hides_missing_column():
    # 第 0 列缺失时，改它的原始输入不应影响任何输出
    enc = build_encoder().eval()
    x_cat, x_con, mask = make_batch()
    mask[:, 0] = True
    with torch.no_grad():
        a = enc(x_cat, x_con, mask)
    x_cat_changed = x_cat.clone()
    x_cat_changed[:, 0] = (x_cat[:, 0] + 1) % CARD[0]
    with torch.no_grad():
        b = enc(x_cat_changed, x_con, mask)
    assert torch.allclose(a, b, atol=1e-6)


def test_gradients_flow():
    # 前向 + 反向，编码器参数应有非零梯度
    enc = build_encoder()
    x_cat, x_con, mask = make_batch()
    out = enc(x_cat, x_con, mask)
    out.sum().backward()
    assert enc.cls_token.grad is not None
    assert enc.cls_token.grad.abs().sum() > 0


def test_attn_bias_fp16_safe():
    # fp16 最小有限值是 -65504，-1e9 会溢出；finfo.min 必须有限
    enc = build_encoder()
    mask = torch.zeros(2, N_CAT + N_CON, dtype=torch.bool)
    mask[:, 0] = True
    bias = enc._attn_bias(mask, torch.float16)
    assert torch.isfinite(bias).all()
    assert bias.min() > -70000.0


def test_cross_attention_output_matches_query_dim():
    # q_dim=32, k_dim=64 -> 输出必须是 (B,Nq,32)，否则 Block 残差加不上
    ca = CrossAttention(q_dim=32, k_dim=64, num_heads=4)
    q = torch.randn(2, 5, 32)
    k = torch.randn(2, 7, 64)
    assert ca(q, k).shape == (2, 5, 32)

    blk = Block(32, num_heads=4, is_cross_attention=True, encoder_dim=64)
    assert blk(q, encoder_hidden_states=k).shape == (2, 5, 32)


def test_zero_categorical_and_custom_con_embedder():
    # 纯连续表格 + 自定义连续编码器插槽（T0.3 的 PLE/PLR 走这条）
    class Double(nn.Module):
        def forward(self, x):  # (B,n_con) -> (B,n_con,d)
            return x.unsqueeze(-1).repeat(1, 1, 8)

    enc = TabularTransformerEncoder(
        n_cat=0, n_con=3, cat_cardinalities=[], d_model=8,
        num_heads=2, num_layers=1, con_embedder=Double(),
    )
    out = enc(torch.zeros(2, 0, dtype=torch.long), torch.randn(2, 3))
    assert out.shape == (2, 1 + 3, 8)


def test_ema_updates_and_freezes():
    # EMA 参数不参与训练，update 后按动量靠近在线网络
    online = torch.nn.Linear(4, 2)
    ema = EMAWrapper(online, decay=0.9)
    assert all(not p.requires_grad for p in ema.ema.parameters())
    before = ema.ema.weight.detach().clone()
    with torch.no_grad():
        online.weight.add_(1.0)
    ema.update()
    expected = before * 0.9 + (before + 1.0) * 0.1
    assert torch.allclose(ema.ema.weight, expected, atol=1e-6)


def test_ema_stays_eval_after_train():
    # Lightning 每轮会递归 .train(True)，EMA 必须被锁回 eval
    ema = EMAWrapper(torch.nn.Linear(4, 2))
    ema.train()
    assert ema.ema.training is False


def test_ema_does_not_duplicate_online_params():
    # 在线网络不注册为子模块，state_dict 里只有 ema.* 一份
    ema = EMAWrapper(torch.nn.Linear(4, 2))
    keys = list(ema.state_dict().keys())
    assert keys and all(k.startswith("ema.") for k in keys)


def test_image_encoder_shapes():
    # 输入 (2,3,64,64) -> pooled (2,2048)、特征图 (2,2048,2,2)
    enc = ResNet50Encoder(pretrained=False).eval()
    with torch.no_grad():
        out = enc(torch.randn(2, 3, 64, 64))
    assert out["pooled"].shape == (2, 2048)
    assert out["feature_map"].shape == (2, 2048, 2, 2)
