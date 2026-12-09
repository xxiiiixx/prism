"""Stage 1 训练封装验收。"""

import torch
import torch.nn.functional as F

from prism.losses.soft_nca_itm import soft_nca_loss
from prism.models.stage1_module import Stage1Module

N_CAT, N_CON = 4, 13
CARD = [8, 5, 3, 12]


def build_model():
    return Stage1Module(
        n_cat=N_CAT, n_con=N_CON, cat_cardinalities=CARD,
        d_model=64, projection_dim=32, num_heads=4, num_layers=1,
        pretrained_image=False, con_embedder_kind="linear",
    )


def make_batch(batch_size=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x_cat = torch.stack(
        [torch.randint(0, c, (batch_size,), generator=g) for c in CARD], dim=1
    )
    x_con = torch.randn(batch_size, N_CON, generator=g)
    mask = torch.zeros(batch_size, N_CAT + N_CON, dtype=torch.bool)
    view = torch.randn(batch_size, 3, 64, 64, generator=g)
    return {
        "view1": view,
        "view2": view.clone(),
        "clean_image": view.clone(),
        "x_cat": x_cat,
        "x_con": x_con,
        "mask": mask,
        "masked_cat": x_cat.clone(),
        "masked_con": x_con.clone(),
        "entity_id": torch.arange(batch_size),
        "label": torch.zeros(batch_size, dtype=torch.long),
    }


def test_training_step_runs_and_backprops():
    model = build_model()
    loss = model.training_step(make_batch(), 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.core.proj_i.net[0].weight.grad is not None
    assert model.core.proj_i.net[0].weight.grad.abs().sum() > 0


def test_queue_filled_after_step():
    model = build_model()
    model.training_step(make_batch(4), 0)
    assert len(model.queue) == 4


def test_ema_updates_in_batch_end():
    model = build_model()
    before = model.ema.ema.proj_i.net[0].weight.detach().clone()
    with torch.no_grad():
        model.core.proj_i.net[0].weight.add_(1.0)
    model.on_train_batch_end(None, make_batch(), 0)
    assert not torch.equal(before, model.ema.ema.proj_i.net[0].weight)



def test_entity_block_masks_same_entity_only():
    entity = torch.tensor([1, 1, 2])
    block = Stage1Module._entity_block(entity)
    assert bool(block[0, 1]) and bool(block[1, 0])
    assert not bool(block[0, 0])
    assert not bool(block[0, 2])


def test_nca_all_blocked_returns_zero():
    sim = torch.randn(2, 2)
    cat = torch.zeros(2, 1, dtype=torch.long)
    con = torch.randn(2, 1)
    block = torch.ones(2, 2, dtype=torch.bool)
    lc, lk = soft_nca_loss(sim, cat, con, cat, con, [3], block=block)
    assert lc.item() == 0.0 and lk.item() == 0.0


def test_validation_step_runs():
    model = build_model()
    loss = model.validation_step(make_batch(), 0)
    assert torch.isfinite(loss)


def test_optimizer_has_warmup_scheduler():
    model = build_model()
    cfg = model.configure_optimizers()
    assert "optimizer" in cfg
    assert "lr_scheduler" in cfg
