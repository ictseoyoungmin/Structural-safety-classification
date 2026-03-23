from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_replay_transform(img_size: int, use_preset: bool = False) -> A.ReplayCompose:
    """Train preprocessing with optional physics_solution-style preset."""
    if use_preset:
        return A.ReplayCompose(
            [
                A.Resize(img_size, img_size),
                A.ColorJitter(
                    brightness=0.35,
                    contrast=0.35,
                    saturation=0.20,
                    hue=0.04,
                    p=0.5,
                ),
                A.GaussianBlur(blur_limit=(3, 5), sigma_limit=(0.1, 1.6), p=0.35),
                A.Sharpen(alpha=(0.1, 0.3), lightness=(0.8, 1.0), p=0.2),
                A.Perspective(scale=(0.02, 0.10), p=0.35),
                A.Affine(
                    rotate=(-7, 7),
                    translate_percent=(-0.05, 0.05),
                    scale=(0.92, 1.08),
                    p=1.0,
                ),
                A.CoarseDropout(
                    num_holes_range=(1, 3),
                    hole_height_range=(max(4, img_size // 32), max(8, img_size // 12)),
                    hole_width_range=(max(4, img_size // 32), max(8, img_size // 12)),
                    fill=0,
                    p=0.10,
                ),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )

    return A.ReplayCompose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.05,
                p=0.6,
            ),
            A.GaussNoise(std_range=(0.02, 0.05), mean_range=(0.0, 0.0), p=0.3),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_eval_transform(img_size: int, use_preset: bool = False) -> A.Compose:
    """Deterministic preprocessing for val/test."""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
