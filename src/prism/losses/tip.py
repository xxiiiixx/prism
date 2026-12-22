"""TIP 双向对比、图表匹配和遮挡重建，遵循 siyi-wind/TIP 三任务预训练。"""

import torch
from torch.nn import functional as F


def contrastive_loss(image, table, temperature):
    """投影向量 → 批内双向交叉熵和图表配对分数。"""
    scores = F.normalize(image) @ F.normalize(table).T / temperature
    labels = torch.arange(len(image), device=image.device)
    return (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2, scores


@torch.no_grad()
def negative_indices(scores):
    """按相似度抽取错配对象，排除自己，同一批至少要有两条记录。"""
    if len(scores) < 2:
        raise ValueError("TIP 匹配任务至少需要两条记录")
    weights = scores.softmax(dim=1) + 1e-4
    weights.fill_diagonal_(0)
    return torch.multinomial(weights, 1).squeeze(1)


def matching_loss(logits):
    """按原配、换图、换表的顺序监督 3B 对图表。"""
    labels = torch.arange(len(logits), device=logits.device) < len(logits) // 3
    return F.cross_entropy(logits, labels.long())


def reconstruction_terms(logits, values, batch, offsets):
    """返回逐格误差和掩码，方便跨批按真实缺失格数求平均。"""
    target = batch['x_cat'] + offsets
    prob = logits.softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    cat = -(prob + 1e-8).log()
    con = (values - batch['x_con']).square()
    n_cat = len(offsets)
    return cat, con, batch['mask'][:, :n_cat], batch['mask'][:, n_cat:]


def reconstruction_loss(cat, con, mask_cat, mask_con):
    """类别和连续值各占一半，未遮住某类字段时该项为零。"""
    cat_mean = (cat * mask_cat).sum() / mask_cat.sum().clamp_min(1)
    con_mean = (con * mask_con).sum() / mask_con.sum().clamp_min(1)
    return (cat_mean + con_mean) / 2
