"""训练独立 TIP 基线。用 smoke=true 试跑两轮，每轮两步。"""

import sys
from pathlib import Path

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig
from torch.utils.data import DataLoader, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from prism.data.datasets import DVMDataset  # noqa: E402
from prism.models.tip_module import TIPModule  # noqa: E402


def seed_augmentation(worker_id):
    # Albumentations 独立维护随机数状态，避免多个 worker 重复同一串增强。
    worker = get_worker_info()
    if worker is not None and isinstance(worker.dataset, DVMDataset):
        worker.dataset.transform.set_random_seed(worker.seed % 2**32)


@hydra.main(version_base=None, config_path='../configs', config_name='tip')
def main(cfg: DictConfig):
    L.seed_everything(cfg.seed, workers=True)
    run = Path(HydraConfig.get().runtime.output_dir)
    ds = cfg.dataset
    train = DVMDataset(ds.root, 'train', image_size=ds.image_size,
                       corruption_rate=ds.corruption_rate, augmentation_rate=ds.augmentation_rate,
                       replace_special_rate=ds.replace_special_rate, replace_random_rate=ds.replace_random_rate)
    train.transform.set_random_seed(cfg.seed)
    masks = torch.load(Path(ds.root) / 'masks' / f'{ds.val_mask}.pt', weights_only=True)
    val = DVMDataset(ds.root, 'val', image_size=ds.image_size, corruption_rate=0, fixed_masks=masks.numpy())
    if masks.dtype != torch.bool or masks.shape != val.raw.shape:
        raise ValueError('验证掩码与表格不匹配')
    train_loader = DataLoader(train, batch_size=ds.batch_size, shuffle=True, pin_memory=True,
                              num_workers=ds.num_workers, persistent_workers=ds.num_workers > 0,
                              worker_init_fn=seed_augmentation)
    val_loader = DataLoader(val, batch_size=ds.batch_size, num_workers=ds.num_workers, pin_memory=True,
                            persistent_workers=ds.num_workers > 0)
    model = TIPModule(cat_cards=train.meta['cat_cardinalities'], n_con=len(train.con_cols), **dict(cfg.tip))
    checkpoint = ModelCheckpoint(dirpath=run / 'checkpoints', filename='best', monitor='val/loss',
                                 mode='min', save_top_k=1, save_last=True, enable_version_counter=False)
    trainer = L.Trainer(
        accelerator=cfg.trainer.accelerator, devices=1, precision=cfg.trainer.precision,
        max_epochs=2 if cfg.smoke else cfg.trainer.max_epochs,
        limit_train_batches=2 if cfg.smoke else 1.0, limit_val_batches=2 if cfg.smoke else 1.0,
        logger=CSVLogger(save_dir=str(run), name='logs', version='', flush_logs_every_n_steps=1),
        callbacks=[checkpoint, LearningRateMonitor(logging_interval='epoch')],
        log_every_n_steps=1 if cfg.smoke else 25, num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    print(f'run={run} train={len(train)} val={len(val)} batches={len(train_loader)}')
    trainer.fit(model, train_loader, val_loader)
    if torch.cuda.is_available():
        print(f'peak_reserved_GiB={torch.cuda.max_memory_reserved() / 2**30:.2f}')


if __name__ == '__main__':
    main()
