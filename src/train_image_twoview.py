from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .utils import LABEL_MAP, seed_everything


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class ImageRecord:
    sample_id: str
    front_path: str
    top_path: str
    label: int


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Top/Front two-view image training")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--backbone", type=str, default="convnext_small")
    p.add_argument("--fusion", type=str, default="concat_diff_prod", choices=["concat", "concat_diff_prod"])
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--use_dev_as_val", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["sgd", "adamw"])
    p.add_argument("--sgd_momentum", type=float, default=0.9)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--max_epochs", type=int, default=30)
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--precision", type=str, default="16-mixed")
    p.add_argument("--matmul_precision", type=str, default="high", choices=["medium", "high", "highest"])
    p.add_argument("--grad_clip_val", type=float, default=1.0)
    p.add_argument("--accumulate_grad_batches", type=int, default=1)
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints_twoview_image")
    return p


def _read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _preprocess_image(img: np.ndarray, img_size: int) -> torch.Tensor:
    x = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    x = x.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))
    return torch.from_numpy(x)


def _load_records(data_dir: str, split: str, csv_name: str) -> List[ImageRecord]:
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    df["id"] = df["id"].astype(str)
    df["label_int"] = df["label"].map(LABEL_MAP)
    if df["label_int"].isna().any():
        bad = sorted(df[df["label_int"].isna()]["label"].unique().tolist())
        raise ValueError(f"Unknown labels in {csv_name}: {bad}")

    records: List[ImageRecord] = []
    for sid, y in zip(df["id"].tolist(), df["label_int"].astype(int).tolist()):
        base = os.path.join(data_dir, split, sid)
        front = os.path.join(base, "front.png")
        top = os.path.join(base, "top.png")
        if os.path.isfile(front) and os.path.isfile(top):
            records.append(ImageRecord(sample_id=sid, front_path=front, top_path=top, label=int(y)))
    return records


class TwoViewImageDataset(Dataset):
    def __init__(self, records: List[ImageRecord], img_size: int):
        self.records = records
        self.img_size = int(img_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        front = _preprocess_image(_read_rgb(r.front_path), self.img_size)
        top = _preprocess_image(_read_rgb(r.top_path), self.img_size)
        return {
            "front": front,
            "top": top,
            "label": torch.tensor(int(r.label), dtype=torch.long),
            "sample_id": r.sample_id,
        }


class TwoViewImageDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        img_size: int,
        batch_size: int,
        num_workers: int,
        val_ratio: float,
        seed: int,
        use_dev_as_val: bool,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.seed = seed
        self.use_dev_as_val = use_dev_as_val
        self.train_ds: Optional[Dataset] = None
        self.val_ds: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None):
        train_records = _load_records(self.data_dir, "train", "train.csv")
        if len(train_records) == 0:
            raise RuntimeError("No train records found")

        if self.use_dev_as_val and os.path.isfile(os.path.join(self.data_dir, "dev.csv")):
            val_records = _load_records(self.data_dir, "dev", "dev.csv")
            if len(val_records) == 0:
                raise RuntimeError("use_dev_as_val is set but no valid dev records found")
            tr = train_records
            va = val_records
        else:
            y = np.array([int(r.label) for r in train_records], dtype=np.int64)
            tr_idx, va_idx = train_test_split(
                np.arange(len(train_records)),
                test_size=self.val_ratio,
                random_state=self.seed,
                stratify=y,
                shuffle=True,
            )
            tr = [train_records[i] for i in tr_idx]
            va = [train_records[i] for i in va_idx]

        self.train_ds = TwoViewImageDataset(tr, self.img_size)
        self.val_ds = TwoViewImageDataset(va, self.img_size)

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )


class TwoViewImageClassifier(nn.Module):
    def __init__(self, backbone: str, fusion: str, dropout: float = 0.2, num_classes: int = 2):
        super().__init__()
        self.fusion = fusion
        self.front_encoder = timm.create_model(backbone, pretrained=True, num_classes=0, global_pool="avg")
        self.top_encoder = timm.create_model(backbone, pretrained=True, num_classes=0, global_pool="avg")

        d = int(getattr(self.front_encoder, "num_features"))
        fused_dim = d * (2 if fusion == "concat" else 4)
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def extract_fused(self, front: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        f = self.front_encoder(front)
        t = self.top_encoder(top)
        if self.fusion == "concat":
            return torch.cat([f, t], dim=-1)
        return torch.cat([f, t, (f - t).abs(), f * t], dim=-1)

    def forward(self, front: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        z = self.extract_fused(front, top)
        return self.head(z)


class TwoViewImageLitModule(pl.LightningModule):
    def __init__(
        self,
        backbone: str,
        fusion: str,
        lr: float,
        weight_decay: float,
        optimizer: str,
        sgd_momentum: float,
        dropout: float,
        label_smoothing: float,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = TwoViewImageClassifier(backbone=backbone, fusion=fusion, dropout=dropout)

    def forward(self, front: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        return self.model(front, top)

    def training_step(self, batch, batch_idx):
        logits = self.model(batch["front"], batch["top"])
        y = batch["label"]
        loss = F.cross_entropy(logits, y, label_smoothing=float(self.hparams.label_smoothing))
        acc = (torch.argmax(logits, dim=-1) == y).float().mean()
        bs = int(y.size(0))
        self.log("train_logloss", loss, on_step=True, on_epoch=True, batch_size=bs)
        self.log("train_acc", acc, on_step=False, on_epoch=True, batch_size=bs)
        return loss

    def validation_step(self, batch, batch_idx):
        logits = self.model(batch["front"], batch["top"])
        y = batch["label"]
        loss = F.cross_entropy(logits, y)
        acc = (torch.argmax(logits, dim=-1) == y).float().mean()
        bs = int(y.size(0))
        self.log("val_logloss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
        self.log("val_acc", acc, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
        return {"val_logloss": loss}

    def configure_optimizers(self):
        if self.hparams.optimizer == "sgd":
            opt = torch.optim.SGD(
                self.parameters(),
                lr=float(self.hparams.lr),
                momentum=float(self.hparams.sgd_momentum),
                nesterov=True,
                weight_decay=float(self.hparams.weight_decay),
            )
        else:
            opt = torch.optim.AdamW(
                self.parameters(),
                lr=float(self.hparams.lr),
                weight_decay=float(self.hparams.weight_decay),
            )
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.trainer.max_epochs))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)
    torch.set_float32_matmul_precision(args.matmul_precision)

    os.makedirs(args.ckpt_dir, exist_ok=True)

    dm = TwoViewImageDataModule(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        seed=args.seed,
        use_dev_as_val=bool(args.use_dev_as_val),
    )

    model = TwoViewImageLitModule(
        backbone=args.backbone,
        fusion=args.fusion,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        sgd_momentum=args.sgd_momentum,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
    )

    logger = TensorBoardLogger(save_dir=args.log_dir, name="twoview_image")
    ckpt = ModelCheckpoint(
        dirpath=args.ckpt_dir,
        monitor="val_logloss",
        mode="min",
        save_top_k=1,
        filename="epoch{epoch:02d}-val_logloss{val_logloss:.5f}",
        save_last=False,
    )

    strategy = "auto"
    if int(args.devices) > 1 and args.accelerator != "cpu":
        strategy = "ddp_find_unused_parameters_true"

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        strategy=strategy,
        precision=args.precision,
        gradient_clip_val=args.grad_clip_val,
        accumulate_grad_batches=max(1, int(args.accumulate_grad_batches)),
        logger=logger,
        callbacks=[ckpt],
        log_every_n_steps=20,
        deterministic=False,
    )

    trainer.fit(model, datamodule=dm)
    print(f"Best checkpoint: {ckpt.best_model_path}")


if __name__ == "__main__":
    main()
