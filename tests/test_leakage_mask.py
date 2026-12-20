"""T3.3 防泄露验收：Top-K 候选绝不包含同 entity。"""

import torch
import torch.nn.functional as F

from prism.models.retrieval.cache_builder import build_topk, build_cache, build_support_index


def test_topk_never_contains_same_entity():
    torch.manual_seed(0)
    feats = F.normalize(torch.randn(64, 16), dim=-1)
    entity = torch.tensor([i % 8 for i in range(64)])
    idx = build_topk(feats, entity, k=10)
    for i in range(64):
        assert not (entity[idx[i]] == entity[i]).any()


def test_topk_shape_and_no_self():
    feats = F.normalize(torch.randn(30, 8), dim=-1)
    entity = torch.arange(30)          # 每条唯一 entity
    idx = build_topk(feats, entity, k=5)
    assert idx.shape == (30, 5)
    for i in range(30):
        assert i not in idx[i].tolist()


def test_build_cache_end_to_end(tmp_path):
    # 用极简 core 占位，验证缓存落盘与 topk 形状
    class DummyCore(torch.nn.Module):
        def forward(self, image, x_cat, x_con, mask):
            b = image.shape[0]
            return {
                "image": torch.randn(b, 16),
                "spec": torch.randn(b, 16),
                "pooled": torch.randn(b, 32),
            }

    batches = []
    for _ in range(2):
        batches.append({
            "clean_image": torch.randn(4, 3, 8, 8),
            "x_cat": torch.randint(0, 3, (4, 4)),
            "x_con": torch.randn(4, 13),
            "mask": torch.zeros(4, 17, dtype=torch.bool),
            "entity_id": torch.arange(4),
            "label": torch.zeros(4, dtype=torch.long),
        })

    path = build_cache(DummyCore(), batches, "cpu", tmp_path, topk=3)
    data = torch.load(path)
    assert data["topk"].shape == (8, 3)
    assert not (data["entity_id"][:, None] == data["entity_id"][data["topk"]]).any()

    support_path = build_support_index(DummyCore(), batches, "cpu", tmp_path,
                                       tables=(torch.zeros(8, 4, dtype=torch.long),
                                               torch.zeros(8, 13)))
    support = torch.load(support_path)
    assert "topk" not in support
    assert support["spec"].shape == (8, 16)
    assert support["cat"].shape == (8, 4) and support["con"].shape == (8, 13)
