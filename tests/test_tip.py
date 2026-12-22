"""TIP 预训练与填补评估的最小回归测试。"""

import math
import runpy
from pathlib import Path

import pytest
import torch

from prism.losses.tip import (
    contrastive_loss,
    matching_loss,
    negative_indices,
    reconstruction_loss,
)
from prism.models.tip_module import TIPModule


def test_losses_and_sampling():
    z = torch.eye(3)
    itc, scores = contrastive_loss(z, z, 0.1)
    assert itc.item() == pytest.approx(math.log(1 + 2 * math.exp(-10)), abs=1e-7)
    assert (negative_indices(scores) != torch.arange(3)).all()
    with pytest.raises(ValueError):
        negative_indices(scores[:1, :1])
    assert matching_loss(torch.tensor([[0., 10.], [10., 0.], [10., 0.]])).item() < 0.001
    loss = reconstruction_loss(torch.tensor([7.]), torch.tensor([1., 3.]),
                               torch.tensor([False]), torch.tensor([True, True]))
    assert loss.item() == 1.0


def test_masked_values_hidden_and_joint_gradients(monkeypatch):
    torch.manual_seed(2022)
    model = TIPModule([3, 2], 2, dim=16, layers=1).eval()
    monkeypatch.setattr(model, 'log_dict', lambda *args, **kwargs: None)
    image = torch.randn(3, 3, 32, 32)
    cat, con = torch.zeros(3, 2, dtype=torch.long), torch.randn(3, 2)
    batch = {
        'clean_image': image, 'view2': image, 'mask': torch.tensor([[True, False] * 2] * 3),
        'masked_cat': cat.clone(), 'masked_con': con.clone(), 'corrupt_cat': cat, 'corrupt_con': con,
        'x_cat': cat, 'x_con': con,
    }
    with torch.no_grad():
        before = model(batch)
        batch['masked_cat'][:, 0] = 2
        batch['masked_con'][:, 0] += 100
        after = model(batch)
        assert before[0].shape == (3, 2, 5) and before[1].shape == (3, 2)
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    model.train()
    loss = model.training_step(batch, 0)
    assert torch.isfinite(loss)
    loss.backward()
    for module in model.children():
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_eval_global_and_column_predictions():
    evaluate = runpy.run_path(str(Path(__file__).parents[1] / 'scripts/eval_tip.py'))['metrics']
    logits = torch.tensor([[[0., 1., 9., 0.], [0., 0., 1., 0.]]])
    out = evaluate(logits, torch.tensor([[2., 999.]]), torch.tensor([[1., 0., 0., 0.]]),
                   torch.tensor([[True, True, True, False]]), [2, 2])
    assert out['acc'] == 1 and out['global_acc'] == 0.5
    assert out['cat_nll'] == pytest.approx(math.log(1 + math.exp(-1)))
    assert out['rmse'] == out['mae'] == 2 and out['huber'] == 1.5
