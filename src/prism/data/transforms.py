"""官方 DVM 图像增强（albumentations）。

输入: HWC uint8 numpy
输出: CHW float tensor，值域 [0, 1]
参数与官方 grab_image_augmentations 的 augmentation_speedup 分支一致。
"""

from __future__ import annotations

import albumentations as A
import numpy as np
import torch


def _to_tensor(image: np.ndarray, **kwargs) -> torch.Tensor:
    # HWC uint8 -> CHW float [0,1]，等价官方的 convert_to_ts
    x = np.clip(image, 0, 255) / 255.0
    return torch.from_numpy(x).float().permute(2, 0, 1)


def build_train_transform(image_size: int = 128,
                          crop_scale_lower: float = 0.08) -> A.Compose:
    # 官方顺序: 颜色 -> 灰度 -> 模糊 -> 裁剪 -> 翻转 -> 转张量
    return A.Compose([
        A.ColorJitter(brightness=0.8, contrast=0.8, saturation=0.8, p=0.8),
        A.ToGray(p=0.2),
        A.GaussianBlur(blur_limit=(29, 29), sigma_limit=(0.1, 2.0), p=0.5),
        A.RandomResizedCrop(
            size=(image_size, image_size),
            scale=(crop_scale_lower, 1.0),
            ratio=(0.75, 1.3333333333333333),
        ),
        A.HorizontalFlip(p=0.5),
        A.Lambda(name="to_tensor", image=_to_tensor),
    ])


def build_eval_transform(image_size: int = 128) -> A.Compose:
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Lambda(name="to_tensor", image=_to_tensor),
    ])
