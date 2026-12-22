"""按训练目录评估 TIP 的 best 和 last。试跑只读验证集前两批。"""

import argparse
import json
import sys
from itertools import islice
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from prism.data.datasets import DVMDataset  # noqa: E402
from prism.evaluation.point_metrics import point_metrics  # noqa: E402
from prism.models.tip_module import TIPModule  # noqa: E402


def metrics(logits, values, truth, mask, cards):
    """按所有缺失格汇总。主结果限定本列合法类别，另报原版全局分类。"""
    n = len(cards)
    cat, con = truth[:, :n].long(), truth[:, n:]
    mc, mn = mask[:, :n], mask[:, n:]
    offsets = torch.tensor([0] + cards[:-1]).cumsum(0)
    ids = torch.arange(sum(cards))
    invalid = (ids < offsets[:, None]) | (ids >= (offsets + torch.tensor(cards))[:, None])
    local = logits.masked_fill(invalid, -torch.inf)
    pred = torch.cat([local.argmax(-1) - offsets, values], dim=1)
    out = point_metrics(pred.numpy(), truth.numpy(), mask.numpy(), n)
    out.update(rows=len(truth), n_cat=int(mc.sum()), n_con=int(mn.sum()),
               huber=F.huber_loss(values[mn].double(), con[mn].double()).item())
    target = cat + offsets
    for prefix, scores in [('', local), ('global_', logits)]:
        p = scores.softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        out[prefix + 'cat_nll'] = -p[mc].clamp_min(1e-8).double().log().mean().item()
        out[prefix + 'correct'] = int((scores.argmax(-1)[mc] == target[mc]).sum())
    out['global_acc'] = out['global_correct'] / out['n_cat']
    return out


@torch.inference_mode()
def evaluate(path, loader, smoke):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TIPModule.load_from_checkpoint(path, map_location='cpu', strict=True).eval().to(device)
    batches = islice(loader, 2) if smoke else loader
    outputs = []
    for batch in batches:
        inputs = {k: batch[k].to(device) for k in ('clean_image', 'masked_cat', 'masked_con', 'mask')}
        logits, values = model(inputs)
        truth = torch.cat([batch['x_cat'], batch['x_con']], dim=1)
        outputs.append((logits.cpu(), values.cpu(), truth, batch['mask']))
    logits, values, truth, mask = [torch.cat(parts) for parts in zip(*outputs, strict=True)]
    result = metrics(logits, values, truth, mask, model.hparams['cat_cards'])
    return dict(checkpoint=str(path), batches=len(outputs), **result)


def main(run: Path):
    cfg = OmegaConf.load(run / '.hydra/config.yaml')
    if not isinstance(cfg, DictConfig):
        raise ValueError('训练配置应为字典')
    ds = cfg.dataset
    smoke = cfg['smoke']
    split, name = ('val', ds.val_mask) if smoke else ('test', ds.test_mask)
    masks = torch.load(Path(ds.root) / 'masks' / f'{name}.pt', weights_only=True)
    data = DVMDataset(ds.root, split, image_size=ds.image_size, corruption_rate=0, fixed_masks=masks.numpy())
    if masks.dtype != torch.bool or masks.shape != data.raw.shape:
        raise ValueError('评估掩码与表格不匹配')
    loader = DataLoader(data, batch_size=ds.batch_size, num_workers=ds.num_workers, pin_memory=True)
    for tag in ('best', 'last'):
        result = evaluate(run / 'checkpoints' / f'{tag}.ckpt', loader, smoke)
        report = json.dumps(dict(mask=name, smoke=smoke, **result), indent=2, allow_nan=False)
        (run / f'{name}_{tag}.json').write_text(report + '\n', encoding='utf-8')
        print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    main(parser.parse_args().run)
