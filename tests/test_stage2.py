"""Stage 2 训练封装验收。"""

import math

import pytest
import torch
from lightning import Trainer
from torch.utils.data import DataLoader

from prism.models.stage1_module import Stage1Module
from prism.models.stage2_module import Stage2Module

N_CAT, N_CON, DB = 4, 13, 64
CARDS = [22, 12, 3, 11]
PROJ = 128


def make_cache(path):
    g = torch.Generator().manual_seed(0)
    n = DB
    cache = {
        "image": torch.randn(n, PROJ, generator=g),
        "spec": torch.randn(n, PROJ, generator=g),
        "entity_id": torch.arange(n),
        "label": torch.randint(0, 10, (n,), generator=g),
        "cat": torch.randint(0, 2, (n, N_CAT), generator=g),
        "con": torch.randn(n, N_CON, generator=g),
    }
    torch.save(cache, path)
    return cache


def build_module(tmp_path, topk=8):
    cache_path = tmp_path / "cache.pt"
    make_cache(cache_path)
    core = Stage1Module(
        n_cat=N_CAT, n_con=N_CON, cat_cardinalities=CARDS,
        d_model=64, projection_dim=PROJ, num_heads=4, num_layers=1,
        pretrained_image=False, con_embedder_kind="linear",
    ).core
    return Stage2Module(
        n_cat=N_CAT, n_con=N_CON, cat_cards=CARDS,
        core=core, cache_path=str(cache_path), topk=topk, k=5,
    )


def make_batch(b=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {
        "clean_image": torch.randn(b, 3, 64, 64, generator=g),
        "masked_cat": torch.randint(0, 2, (b, N_CAT), generator=g),
        "masked_con": torch.randn(b, N_CON, generator=g),
        "mask": torch.zeros(b, N_CAT + N_CON, dtype=torch.bool),
        "entity_id": torch.arange(100, 100 + b),
        "row_idx": torch.arange(b),
        "x_cat": torch.randint(0, 2, (b, N_CAT), generator=g),
        "x_con": torch.randn(b, N_CON, generator=g),
    }


def test_impute_shapes(tmp_path):
    model = build_module(tmp_path)
    batch = make_batch()
    batch["mask"][:, [0, 5]] = True
    pred_con, pred_probs, rerank_loss = model._impute(batch)
    assert torch.isfinite(rerank_loss)
    assert pred_con.shape == (4, N_CON)
    assert [p.shape for p in pred_probs] == [(4, c) for c in CARDS]


def test_training_step_backprops(tmp_path):
    model = build_module(tmp_path)
    batch = make_batch()
    batch["mask"][:, [0, 5]] = True
    batch["x_cat"][:, 0] = 2  # 缓存邻居只含类别 0 和 1
    loss = model.training_step(batch, 0)
    assert torch.isfinite(loss)
    loss.backward()
    grad = model.reranker.mlp[-1].weight.grad
    assert isinstance(grad, torch.Tensor)
    assert grad[5].abs().sum() > 0
    assert not grad[~batch["mask"][0]].any()
    assert model.calib.mlp[0].weight.grad is not None
    assert model.calib.cat_head.weight.grad.abs().sum() > 0
    assert model.calib.transfer_head.weight.grad.abs().sum() > 0



@pytest.mark.parametrize("tag", ["train", "val"])
def test_category_loss_averages_masked_cells(monkeypatch, tag):
    model = Stage2Module(
        n_cat=2, n_con=1, cat_cards=[2, 2], core=torch.nn.Identity(), rerank_weight=0.05,
    )
    pred_con = torch.zeros(2, 1)
    probs = [torch.tensor([[0.8, 0.2], [0.5, 0.5]]),
             torch.tensor([[0.25, 0.75], [0.9, 0.1]])]
    monkeypatch.setattr(model, "_impute", lambda batch: (pred_con, probs, torch.tensor(2.0)))
    metrics = {}
    model._trainer = object()
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: metrics.update(values))
    batch = {
        "mask": torch.tensor([[True, True, False], [True, False, False]]),
        "x_cat": torch.zeros(2, 2, dtype=torch.long),
        "x_con": torch.zeros(2, 1),
    }

    loss, _, _ = model._loss(batch, tag)
    expected_cat = -torch.tensor([0.8, 0.5, 0.25]).log().mean()
    torch.testing.assert_close(loss, 0.2 * expected_cat + 0.05 * 2.0)
    torch.testing.assert_close(metrics[f"{tag}/loss"], loss)
    torch.testing.assert_close(metrics[f"{tag}/cat"], expected_cat)
    if tag == "train":
        torch.testing.assert_close(metrics["train/acc"], torch.tensor(2 / 3))

    batch["mask"].zero_()
    loss, _, _ = model._loss(batch, tag)
    torch.testing.assert_close(loss, torch.tensor(0.05 * 2.0))
    torch.testing.assert_close(metrics[f"{tag}/cat"], torch.tensor(0.0))


def test_only_calib_is_trainable(tmp_path):
    model = build_module(tmp_path)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(n.startswith(("calib.", "reranker.")) for n in trainable)


def test_validation_metrics_match_full_dataset_across_batch_sizes(monkeypatch):
    model = Stage2Module(n_cat=2, n_con=1, cat_cards=[2, 2], core=torch.nn.Identity())
    rows = {
        "x_cat": torch.zeros(4, 2, dtype=torch.long),
        "x_con": torch.zeros(4, 1),
        "pred_cat": torch.tensor([[0, 1], [1, 0], [1, 0], [1, 1]]),
        "pred_con": torch.tensor([[1.0], [99.0], [-3.0], [99.0]]),
        "mask": torch.tensor([
            [True, False, True], [False, True, False],
            [True, True, True], [True, False, False],
        ]),
    }

    def impute(batch):
        probs = torch.nn.functional.one_hot(batch["pred_cat"], num_classes=2).float()
        return batch["pred_con"], probs.unbind(dim=1), torch.tensor(0.0)

    monkeypatch.setattr(model, "_impute", impute)
    samples = [{key: values[i] for key, values in rows.items()} for i in range(4)]
    trainer = Trainer(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False)
    for batch_size in (2, 4):
        metrics, = trainer.validate(model, DataLoader(samples, batch_size=batch_size), verbose=False)
        assert metrics["val/rmse"] == pytest.approx(math.sqrt(5.0))
        assert metrics["val/acc"] == pytest.approx(3 / 5)

    observed = [dict(sample, mask=torch.zeros_like(sample["mask"])) for sample in samples]
    metrics, = trainer.validate(model, DataLoader(observed, batch_size=2), verbose=False)
    assert math.isnan(metrics["val/rmse"])
    assert math.isnan(metrics["val/acc"])


def test_configured_warmup_then_cosine_decay():
    model = Stage2Module(
        n_cat=1, n_con=1, cat_cards=[2], core=torch.nn.Identity(),
        lr=3e-4, warmup_epochs=10,
    )
    config = model.configure_optimizers()
    optimizer = config["optimizer"]
    scheduler = config["lr_scheduler"]["scheduler"]
    lr_by_epoch = [optimizer.param_groups[0]["lr"]]
    for _ in range(11):
        optimizer.step()
        scheduler.step()
        lr_by_epoch.append(optimizer.param_groups[0]["lr"])

    assert lr_by_epoch[0] == pytest.approx(3e-5)
    assert lr_by_epoch[5] == pytest.approx(1.65e-4)
    assert lr_by_epoch[10] == pytest.approx(3e-4)
    assert lr_by_epoch[11] < lr_by_epoch[10]


@pytest.mark.parametrize("topk", [6, 8])
def test_retrieve_returns_valid_indices(tmp_path, topk):
    model = build_module(tmp_path, topk=topk)
    batch = make_batch()
    batch["mask"][:, 0] = True
    image_q, spec_q = model._encode_query(batch)
    w, scores, cand, top_local = model._retrieve(image_q, spec_q, batch)
    assert cand.shape == (4, topk)
    assert scores.shape == (4, topk, N_CAT + N_CON)
    assert top_local.shape == w.shape == (4, 5, N_CAT + N_CON)
    assert top_local.min() >= 0 and top_local.max() < topk
    torch.testing.assert_close(w.sum(1), torch.ones(4, N_CAT + N_CON))

    # 在线粗排：屏蔽同 entity，且训练/验证一致
    assert model.index is not None
    assert not (model.index.entity[cand] == batch["entity_id"][:, None]).any()
    model.eval()
    _, _, val_cand, _ = model._retrieve(image_q, spec_q, batch)
    torch.testing.assert_close(val_cand, cand)


def test_train_retrieval_rejects_topk_above_support_size(tmp_path):
    model = build_module(tmp_path, topk=DB)
    batch = make_batch()
    image_q, spec_q = model._encode_query(batch)
    with pytest.raises(ValueError, match=f"topk={DB}.*{DB}"):
        model._retrieve(image_q, spec_q, batch)


def test_retrieve_and_initial_rerank_use_alpha_weighted_similarity(tmp_path):
    model = build_module(tmp_path, topk=50).eval()
    batch = make_batch(b=3)
    batch["mask"][0, :] = True
    batch["mask"][1, :14] = True
    image_q, spec_q = model._encode_query(batch)
    _, scores, cand, top_local = model._retrieve(image_q, spec_q, batch)
    assert model.index is not None
    alpha = 1.0 - batch["mask"].float().mean(dim=1)
    sim = (alpha[:, None] * (spec_q @ model.index.spec.t())
           + (1.0 - alpha[:, None]) * (image_q @ model.index.image.t()))
    sim = sim.masked_fill(batch["entity_id"][:, None] == model.index.entity[None, :], float("-inf"))
    coarse, expected_cand = sim.topk(50, dim=-1)
    torch.testing.assert_close(cand, expected_cand)

    # 初始网络修正量为零，每条查询只用自己的 50 个粗排分数做标准化。
    expected = (coarse - coarse.mean(dim=1, keepdim=True)) / coarse.std(dim=1, keepdim=True)
    torch.testing.assert_close(scores, expected.unsqueeze(-1).expand_as(scores))
    torch.testing.assert_close(top_local, torch.arange(5).view(1, 5, 1).expand_as(top_local))


def test_each_field_selects_and_aggregates_its_own_candidates(tmp_path, monkeypatch):
    model = build_module(tmp_path, topk=10).eval()
    batch = make_batch(b=1)
    batch["mask"][:, [0, 1, N_CAT, N_CAT + 1]] = True
    scores = torch.arange(10.).view(1, 10, 1).repeat(1, 1, N_CAT + N_CON)
    scores[:, :, 1::2] = -scores[:, :, 1::2]
    monkeypatch.setattr(model.reranker, "forward", lambda feats: scores)
    weights, _, cand, idx = model._retrieve(*model._encode_query(batch), batch)
    assert idx[0, :, 0].tolist() == [9, 8, 7, 6, 5]
    assert idx[0, :, 1].tolist() == [0, 1, 2, 3, 4]
    pred, probs, _ = model._impute(batch)
    assert model.index is not None
    # 初始校准保留连续原值，类别保留 99% 票数。
    for j in range(2):
        rows = cand[0, idx[0, :, j]]
        anchors = model.index.con[rows, j]
        torch.testing.assert_close(pred[0, j], weights[0, :, N_CAT + j] @ anchors)
        votes = torch.nn.functional.one_hot(model.index.cat[rows, j], CARDS[j]).float()
        calibrated = 0.99 * votes + 0.01 * (1 - votes) / (CARDS[j] - 1)
        torch.testing.assert_close(probs[j][0], weights[0, :, j] @ calibrated)
