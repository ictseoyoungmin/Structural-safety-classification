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
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .utils import LABEL_MAP, seed_everything
from .video_utils import read_video_uniform_frames


try:
    from transformers import VideoMAEModel
except Exception:  # pragma: no cover
    VideoMAEModel = None


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class VideoRecord:
    sample_id: str
    video_path: str
    label: Optional[int]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Video-MAE finetuning for binary stability classification")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--model_name", type=str, default="MCG-NJU/videomae-base")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--video_frames", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw"])
    p.add_argument("--sgd_momentum", type=float, default=0.9)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--max_epochs", type=int, default=20)
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--precision", type=str, default="16-mixed")
    p.add_argument("--matmul_precision", type=str, default="high", choices=["medium", "high", "highest"])
    p.add_argument("--grad_clip_val", type=float, default=1.0)
    p.add_argument("--accumulate_grad_batches", type=int, default=1)
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints_videomae")
    return p


def _preprocess_frame(frame: np.ndarray, img_size: int) -> torch.Tensor:
    x = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
    x = x.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))
    return torch.from_numpy(x)


def _load_video_tensor(video_path: str, num_frames: int, img_size: int) -> torch.Tensor:
    frames = read_video_uniform_frames(video_path, num_frames)
    if len(frames) == 0:
        raise FileNotFoundError(f"Cannot read frames from video: {video_path}")

    if len(frames) < num_frames:
        last = frames[-1]
        while len(frames) < num_frames:
            frames.append(last)
    elif len(frames) > num_frames:
        frames = frames[:num_frames]

    # transformers VideoMAE expects (T,C,H,W)
    return torch.stack([_preprocess_frame(f, img_size) for f in frames], dim=0)


def _load_train_records(data_dir: str) -> List[VideoRecord]:
    df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    df["id"] = df["id"].astype(str)
    df["label_int"] = df["label"].map(LABEL_MAP)
    if df["label_int"].isna().any():
        bad = sorted(df[df["label_int"].isna()]["label"].unique().tolist())
        raise ValueError(f"Unknown labels in train.csv: {bad}")

    records: List[VideoRecord] = []
    for sid, y in zip(df["id"].tolist(), df["label_int"].astype(int).tolist()):
        vpath = os.path.join(data_dir, "train", sid, "simulation.mp4")
        if os.path.isfile(vpath):
            records.append(VideoRecord(sample_id=sid, video_path=vpath, label=int(y)))
    return records


class VideoOnlyDataset(Dataset):
    def __init__(self, records: List[VideoRecord], img_size: int, video_frames: int):
        self.records = records
        self.img_size = int(img_size)
        self.video_frames = int(video_frames)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        video = _load_video_tensor(r.video_path, self.video_frames, self.img_size)
        label = -1 if r.label is None else int(r.label)
        return {
            "video": video,
            "label": torch.tensor(label, dtype=torch.long),
            "sample_id": r.sample_id,
        }


class VideoOnlyDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        img_size: int,
        video_frames: int,
        batch_size: int,
        num_workers: int,
        val_ratio: float,
        seed: int,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.img_size = img_size
        self.video_frames = video_frames
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.seed = seed
        self.train_ds: Optional[Dataset] = None
        self.val_ds: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None):
        records = _load_train_records(self.data_dir)
        if len(records) == 0:
            raise RuntimeError("No train videos found under train/*/simulation.mp4")

        y = np.array([int(r.label) for r in records], dtype=np.int64)
        tr_idx, va_idx = train_test_split(
            np.arange(len(records)),
            test_size=self.val_ratio,
            random_state=self.seed,
            stratify=y,
            shuffle=True,
        )
        tr = [records[i] for i in tr_idx]
        va = [records[i] for i in va_idx]

        self.train_ds = VideoOnlyDataset(tr, self.img_size, self.video_frames)
        self.val_ds = VideoOnlyDataset(va, self.img_size, self.video_frames)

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


class VideoMAEClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        if VideoMAEModel is None:
            raise RuntimeError(
                "transformers is not installed. Install with: pip install transformers"
            )

        try:
            self.encoder = VideoMAEModel.from_pretrained(model_name)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load Video-MAE model '{model_name}'. "
                "Check internet access/model name or pass a local model path."
            ) from e

        d = int(self.encoder.config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(dropout),
            nn.Linear(d, num_classes),
        )

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        # video: (B,T,C,H,W)
        out = self.encoder(pixel_values=video)
        feat = out.last_hidden_state.mean(dim=1)
        return self.head(feat)


class VideoMAELitModule(pl.LightningModule):
    def __init__(
        self,
        model_name: str,
        lr: float,
        weight_decay: float,
        optimizer: str,
        sgd_momentum: float,
        dropout: float,
        label_smoothing: float,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = VideoMAEClassifier(model_name=model_name, dropout=dropout)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        return self.model(video)

    def training_step(self, batch, batch_idx):
        logits = self.model(batch["video"])
        y = batch["label"]
        loss = F.cross_entropy(logits, y, label_smoothing=float(self.hparams.label_smoothing))
        pred = torch.argmax(logits, dim=-1)
        acc = (pred == y).float().mean()
        self.log("train_logloss", loss, on_step=True, on_epoch=True)
        self.log("train_acc", acc, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        logits = self.model(batch["video"])
        y = batch["label"]
        loss = F.cross_entropy(logits, y)
        pred = torch.argmax(logits, dim=-1)
        acc = (pred == y).float().mean()
        self.log("val_logloss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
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

    dm = VideoOnlyDataModule(
        data_dir=args.data_dir,
        img_size=args.img_size,
        video_frames=args.video_frames,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    model = VideoMAELitModule(
        model_name=args.model_name,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        sgd_momentum=args.sgd_momentum,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
    )

    logger = TensorBoardLogger(save_dir=args.log_dir, name="videomae")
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
