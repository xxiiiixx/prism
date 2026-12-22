"""TIP 联合预训练。训练用三项损失，模型选择只看固定掩码重建。"""

import math

import lightning as L
import torch
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from torch import nn

from prism.losses.tip import (
    contrastive_loss,
    matching_loss,
    negative_indices,
    reconstruction_loss,
    reconstruction_terms,
)
from prism.models.backbones import ResNet50Encoder, TabularTransformerEncoder
from prism.models.fusion.tip_interaction import TIPInteraction, TabularPredictor
from prism.models.stage1_module import MLPProjector


class TIPModule(L.LightningModule):
    def __init__(self, cat_cards: list[int], n_con: int, dim: int = 512, layers: int = 4,
                 projection_dim: int = 128, temperature: float = 0.1, lr: float = 3e-4,
                 weight_decay: float = 1.5e-6, warmup_epochs: int = 10, max_epochs: int = 500):
        super().__init__()
        self.save_hyperparameters()
        self.image = ResNet50Encoder(pretrained=False)
        self.table = TabularTransformerEncoder(len(cat_cards), n_con, cat_cards,
                                              d_model=dim, num_layers=layers)
        self.image_projector = MLPProjector(2048, 2048, projection_dim)
        self.table_projector = MLPProjector(dim, dim, projection_dim)
        self.interaction = TIPInteraction(dim, layers)
        self.predictor = TabularPredictor(cat_cards, dim)
        self.itm_head = nn.Linear(dim, 2)

    def reconstruct(self, image_map, batch):
        tab = self.table(batch['masked_cat'], batch['masked_con'], batch['mask'])
        return self.predictor(self.interaction(tab, image_map))

    def forward(self, batch):
        return self.reconstruct(self.image(batch['clean_image'])['feature_map'], batch)

    def _match(self, image_map, tab, scores):
        # 排序与匹配标签一致。只对抽样索引停止梯度，错配特征仍更新编码器。
        other_tab = negative_indices(scores)
        other_image = negative_indices(scores.T)
        tables = torch.cat([tab, tab, tab[other_tab]])
        images = torch.cat([image_map, image_map[other_image], image_map])
        cls = self.interaction(tables, images)[:, 0]
        return matching_loss(self.itm_head(cls))

    def training_step(self, batch, batch_idx):
        # 第二张视图只编码一次。扰动表用于对比和匹配，遮挡表独立重建。
        image = self.image(batch['view2'])
        tab = self.table(batch['corrupt_cat'], batch['corrupt_con'])
        itc, scores = contrastive_loss(self.image_projector(image['pooled']),
                                       self.table_projector(tab[:, 0]), self.hparams['temperature'])
        itm = self._match(image['feature_map'], tab, scores)
        logits, values = self.reconstruct(image['feature_map'], batch)
        mtr = reconstruction_loss(*reconstruction_terms(logits, values, batch, self.table.cat_offsets))
        loss = (itc + itm + mtr) / 3
        self.log_dict({'train/itc': itc, 'train/itm': itm, 'train/mtr': mtr, 'train/loss': loss},
                      on_step=True, on_epoch=True, batch_size=len(tab))
        return loss

    def on_validation_epoch_start(self):
        self.val_totals = torch.zeros(4, dtype=torch.float64, device=self.device)

    def validation_step(self, batch, batch_idx):
        logits, values = self(batch)
        cat, con, mc, mn = reconstruction_terms(logits, values, batch, self.table.cat_offsets)
        self.val_totals += torch.stack([(cat * mc).double().sum(), (con * mn).double().sum(),
                                        mc.sum(), mn.sum()])

    def on_validation_epoch_end(self):
        cat, con, nc, nnumeric = self.val_totals
        if nc == 0 or nnumeric == 0:
            raise ValueError('验证掩码必须同时包含类别和连续缺失格')
        self.log_dict({'val/loss': (cat / nc + con / nnumeric) / 2,
                       'val/cat': cat / nc, 'val/rmse': (con / nnumeric).sqrt()})

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        hp = self.hparams
        warmup = hp['warmup_epochs']
        optimizer = torch.optim.Adam(self.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])

        def scale(epoch):
            # 对齐 lightning-bolts 0.5.0 的按轮调度，第 0 轮学习率为 0。
            if epoch < warmup:
                return epoch / max(1, warmup - 1)
            progress = (epoch - warmup) / max(1, hp['max_epochs'] - warmup)
            return (1 + math.cos(math.pi * progress)) / 2

        return {'optimizer': optimizer, 'lr_scheduler': torch.optim.lr_scheduler.LambdaLR(optimizer, scale)}
