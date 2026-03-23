from __future__ import annotations

import argparse
import os
import warnings

import pytorch_lightning as pl
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from .data import DEFAULT_VJEPA_FEATURE_DIRNAME, StudentDataModule, extract_motion_targets, infer_feature_dim_from_dir
from .train_videomae import VideoMAELitModule
from .train_vjepa import VJEPALitModule
from .utils import seed_everything


class TwoViewKDStudent(nn.Module):
    def __init__(
        self,
        front_backbone: str = "convnext_small",
        top_backbone: str = "efficientnet_b0",
        proj_dim: int = 512,
        dropout: float = 0.2,
        num_classes: int = 2,
    ):
        super().__init__()
        self.front_encoder = self._create_encoder(front_backbone)
        self.top_encoder = self._create_encoder(top_backbone)

        fd = int(getattr(self.front_encoder, "num_features"))
        td = int(getattr(self.top_encoder, "num_features"))

        self.front_proj = nn.Linear(fd, proj_dim)
        self.top_proj = nn.Linear(td, proj_dim)
        self.top_gate = nn.Sequential(nn.LayerNorm(proj_dim), nn.Linear(proj_dim, proj_dim), nn.Sigmoid())

        fused_dim = proj_dim * 4
        self.fused_dim = fused_dim
        self.head = nn.Sequential(nn.LayerNorm(fused_dim), nn.Dropout(dropout), nn.Linear(fused_dim, num_classes))

    @staticmethod
    def _create_encoder(backbone: str) -> nn.Module:
        try:
            return timm.create_model(backbone, pretrained=True, num_classes=0, global_pool="avg")
        except RuntimeError as e:
            msg = str(e)
            if (
                "Missing key(s) in state_dict" in msg
                and "fc_norm" in msg
                and "Unexpected key(s) in state_dict" in msg
                and "norm.weight" in msg
            ):
                warnings.warn(
                    f"Backbone '{backbone}' has pretrained key mismatch with global_pool='avg'. "
                    "Retrying with timm default pooling."
                )
                return timm.create_model(backbone, pretrained=True, num_classes=0)
            raise

    def extract_fused(self, front: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        front_latent = self.front_proj(self.front_encoder(front))
        top_latent = self.top_proj(self.top_encoder(top))
        top_latent = top_latent + self.top_gate(front_latent) * front_latent
        return torch.cat([front_latent, top_latent, (front_latent - top_latent).abs(), front_latent * top_latent], dim=-1)

    def forward(self, front: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_fused(front, top))


class TwoViewKDLitModule(pl.LightningModule):
    def __init__(
        self,
        teacher_ckpt: str,
        teacher_type: str = "videomae",
        front_backbone: str = "convnext_small",
        top_backbone: str = "efficientnet_b0",
        proj_dim: int = 512,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        optimizer: str = "adamw",
        sgd_momentum: float = 0.9,
        dropout: float = 0.2,
        label_smoothing: float = 0.05,
        kd_alpha: float = 0.6,
        kd_temperature: float = 2.0,
        enable_motion_multitask: bool = False,
        aux_motion_weight: float = 0.20,
        aux_onset_weight: float = 0.10,
        aux_severity_weight: float = 0.10,
        motion_targets_csv: str = "",
        extract_motion_targets: bool = False,
        use_preset: bool = False,
        enable_vjepa_align: bool = False,
        vjepa_feature_dir: str = "",
        vjepa_feature_dim: int = 0,
        vjepa_weight: float = 0.10,
        data_dir: str = "",
        img_size: int = 224,
        video_frames: int = 16,
        batch_size: int = 16,
        num_workers: int = 4,
        include_dev_in_train: bool = False,
        dev_train_fraction: float = 0.5,
        seed: int = 42,
        max_epochs: int = 30,
        accelerator: str = "auto",
        devices: int = 1,
        precision: str = "16-mixed",
        matmul_precision: str = "high",
        grad_clip_val: float = 1.0,
        accumulate_grad_batches: int = 1,
        log_dir: str = "logs",
        ckpt_dir: str = "checkpoints_twoview_kd",
        fold_index: int = -1,
        n_folds: int = 1,
        train_sources: str = "train",
    ):
        super().__init__()
        self.save_hyperparameters()

        self.student = TwoViewKDStudent(
            front_backbone=front_backbone,
            top_backbone=top_backbone,
            proj_dim=proj_dim,
            dropout=dropout,
        )

        self.enable_motion_multitask = bool(enable_motion_multitask)
        if self.enable_motion_multitask:
            fused_dim = self.student.fused_dim
            self.motion_reg = nn.Sequential(nn.Linear(fused_dim, fused_dim // 4), nn.GELU(), nn.Linear(fused_dim // 4, 2))
            self.onset_head = nn.Sequential(nn.Linear(fused_dim, fused_dim // 4), nn.GELU(), nn.Linear(fused_dim // 4, 4))
            self.severity_head = nn.Sequential(nn.Linear(fused_dim, fused_dim // 4), nn.GELU(), nn.Linear(fused_dim // 4, 4))

        self.enable_vjepa_align = bool(enable_vjepa_align) and int(vjepa_feature_dim) > 0
        self.vjepa_proj = None
        if self.enable_vjepa_align:
            self.vjepa_proj = nn.Linear(self.student.fused_dim, int(vjepa_feature_dim))

        teacher_type_norm = str(teacher_type).lower()
        if teacher_type_norm == "videomae":
            teacher_module = VideoMAELitModule.load_from_checkpoint(teacher_ckpt, map_location="cpu")
        elif teacher_type_norm == "vjepa":
            teacher_module = VJEPALitModule.load_from_checkpoint(teacher_ckpt, map_location="cpu")
        else:
            raise ValueError(f"Unsupported teacher_type: {teacher_type}")
        self.teacher = teacher_module.model
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

    def forward(self, front: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        return self.student(front, top)

    def _kd_loss(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        temp = float(self.hparams.kd_temperature)
        student_logp = F.log_softmax(student_logits / temp, dim=-1)
        teacher_prob = F.softmax(teacher_logits / temp, dim=-1)
        return F.kl_div(student_logp, teacher_prob, reduction="batchmean") * (temp * temp)

    def _soft_main_loss(self, logits: torch.Tensor, y: torch.Tensor, soft_target: torch.Tensor) -> torch.Tensor:
        hard_unstable = (y == 0).float()
        p_unstable = torch.where(torch.isnan(soft_target), hard_unstable, soft_target).clamp(1e-4, 1.0 - 1e-4)
        target = torch.stack([p_unstable, 1.0 - p_unstable], dim=1)
        return -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()

    def _vjepa_align_loss(self, fused: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = F.normalize(self.vjepa_proj(fused), dim=-1)
        tgt = F.normalize(target, dim=-1)
        return 1.0 - (pred * tgt).sum(dim=-1).mean()

    def training_step(self, batch, batch_idx):
        y = batch["label"]
        fused = self.student.extract_fused(batch["front"], batch["top"])
        logits = self.student.head(fused)
        ce = F.cross_entropy(logits, y, label_smoothing=float(self.hparams.label_smoothing))

        main_loss = ce
        aux_motion = torch.zeros((), device=self.device)
        aux_onset = torch.zeros((), device=self.device)
        aux_severity = torch.zeros((), device=self.device)
        aux_vjepa = torch.zeros((), device=self.device)

        if self.enable_motion_multitask:
            main_loss = self._soft_main_loss(logits, y, batch["soft_target"])
            motion_target = torch.stack([batch["max_diff_first"], batch["mean_diff_prev"]], dim=1)
            valid_motion = ~torch.isnan(motion_target).any(dim=1)
            if bool(valid_motion.any()):
                pred = self.motion_reg(fused[valid_motion])
                tgt = motion_target[valid_motion]
                tgt_norm = torch.stack([tgt[:, 0] / 10.0, tgt[:, 1] / 0.15], dim=1).clamp(0.0, 2.0)
                aux_motion = F.smooth_l1_loss(pred, tgt_norm)

            onset = batch["onset_bucket"]
            valid_onset = onset >= 0
            if bool(valid_onset.any()):
                aux_onset = F.cross_entropy(self.onset_head(fused[valid_onset]), onset[valid_onset])

            severity = batch["severity_bucket"]
            valid_severity = severity >= 0
            if bool(valid_severity.any()):
                aux_severity = F.cross_entropy(self.severity_head(fused[valid_severity]), severity[valid_severity])

        if self.enable_vjepa_align:
            has_vjepa = batch["has_vjepa_feature"].to(self.device)
            if bool(has_vjepa.any()):
                idx = has_vjepa.nonzero(as_tuple=False).squeeze(1)
                aux_vjepa = self._vjepa_align_loss(fused[idx], batch["vjepa_feature"][idx].to(self.device))

        supervised_loss = (
            main_loss
            + float(self.hparams.aux_motion_weight) * aux_motion
            + float(self.hparams.aux_onset_weight) * aux_onset
            + float(self.hparams.aux_severity_weight) * aux_severity
            + float(self.hparams.vjepa_weight) * aux_vjepa
        )

        kd = torch.zeros((), device=self.device)
        has_video = batch["has_video"].to(self.device)
        if bool(has_video.any()):
            video_idx = has_video.nonzero(as_tuple=False).squeeze(1)
            with torch.no_grad():
                teacher_logits = self.teacher(batch["video"][video_idx])
            kd = self._kd_loss(logits[video_idx], teacher_logits)

        alpha = float(self.hparams.kd_alpha)
        loss = alpha * supervised_loss + (1.0 - alpha) * kd

        acc = (torch.argmax(logits, dim=-1) == y).float().mean()
        batch_size = int(y.size(0))
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train_acc", acc, prog_bar=True, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train_logloss", main_loss, on_step=True, on_epoch=True, batch_size=batch_size)
        self.log("train_kd", kd, on_step=True, on_epoch=True, batch_size=batch_size)
        if self.enable_motion_multitask:
            self.log("train_aux_motion", aux_motion, on_step=True, on_epoch=True, batch_size=batch_size)
            self.log("train_aux_onset", aux_onset, on_step=True, on_epoch=True, batch_size=batch_size)
            self.log("train_aux_severity", aux_severity, on_step=True, on_epoch=True, batch_size=batch_size)
        if self.enable_vjepa_align:
            self.log("train_aux_vjepa", aux_vjepa, on_step=True, on_epoch=True, batch_size=batch_size)
        return loss

    def validation_step(self, batch, batch_idx):
        y = batch["label"]
        logits = self.student(batch["front"], batch["top"])
        loss = F.cross_entropy(logits, y)
        acc = (torch.argmax(logits, dim=-1) == y).float().mean()
        batch_size = int(y.size(0))
        self.log("val_logloss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch_size)
        self.log("val_acc", acc, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch_size)
        return {"val_logloss": loss}

    def configure_optimizers(self):
        if str(self.hparams.optimizer).lower() == "sgd":
            optimizer = torch.optim.SGD(
                self.parameters(),
                lr=float(self.hparams.lr),
                momentum=float(self.hparams.sgd_momentum),
                nesterov=True,
                weight_decay=float(self.hparams.weight_decay),
            )
        else:
            optimizer = torch.optim.AdamW(self.parameters(), lr=float(self.hparams.lr), weight_decay=float(self.hparams.weight_decay))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.trainer.max_epochs))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stable two-view KD training with video teacher")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--teacher_ckpt", type=str, required=True)
    p.add_argument("--teacher_type", type=str, default="videomae", choices=["videomae", "vjepa"])
    p.add_argument("--front_backbone", type=str, default="convnext_small")
    p.add_argument("--top_backbone", type=str, default="efficientnet_b0")
    p.add_argument("--proj_dim", type=int, default=512)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--video_frames", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--include_dev_in_train", action="store_true")
    p.add_argument("--dev_train_fraction", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--sgd_momentum", type=float, default=0.9)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--kd_alpha", type=float, default=0.6)
    p.add_argument("--kd_temperature", type=float, default=2.0)
    p.add_argument("--enable_motion_multitask", action="store_true")
    p.add_argument("--motion_targets_csv", type=str, default=None)
    p.add_argument("--extract_motion_targets", action="store_true")
    p.add_argument("--aux_motion_weight", type=float, default=0.20)
    p.add_argument("--aux_onset_weight", type=float, default=0.10)
    p.add_argument("--aux_severity_weight", type=float, default=0.10)
    p.add_argument("--use_preset", action="store_true")
    p.add_argument("--enable_vjepa_align", action="store_true")
    p.add_argument("--vjepa_feature_dir", type=str, default="")
    p.add_argument("--vjepa_feature_dim", type=int, default=0)
    p.add_argument("--vjepa_weight", type=float, default=0.10)
    p.add_argument("--max_epochs", type=int, default=30)
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--precision", type=str, default="16-mixed")
    p.add_argument("--matmul_precision", type=str, default="high", choices=["medium", "high", "highest"])
    p.add_argument("--grad_clip_val", type=float, default=1.0)
    p.add_argument("--accumulate_grad_batches", type=int, default=1)
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints_twoview_kd")
    return p


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)
    torch.set_float32_matmul_precision(args.matmul_precision)

    if not os.path.isfile(args.teacher_ckpt):
        raise FileNotFoundError(f"Teacher checkpoint not found: {args.teacher_ckpt}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    motion_targets_csv = args.motion_targets_csv or os.path.join(args.data_dir, "motion_targets.csv")
    if args.enable_motion_multitask and args.extract_motion_targets:
        if os.path.isfile(motion_targets_csv):
            print(f"Using cached motion targets: {motion_targets_csv}")
        else:
            print(f"Extracting motion targets to: {motion_targets_csv}")
            extract_motion_targets(args.data_dir, motion_targets_csv)

    vjepa_feature_dir = args.vjepa_feature_dir or os.path.join(args.data_dir, DEFAULT_VJEPA_FEATURE_DIRNAME)
    vjepa_feature_dim = int(args.vjepa_feature_dim)
    if args.enable_vjepa_align and vjepa_feature_dim <= 0:
        vjepa_feature_dim = infer_feature_dim_from_dir(vjepa_feature_dir)
        if vjepa_feature_dim <= 0:
            raise RuntimeError(f"Failed to infer V-JEPA feature dim from: {vjepa_feature_dir}")

    dm = StudentDataModule(
        data_dir=args.data_dir,
        img_size=args.img_size,
        video_frames=args.video_frames,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_video=True,
        include_dev_in_train=args.include_dev_in_train,
        dev_train_fraction=args.dev_train_fraction,
        seed=args.seed,
        motion_targets_csv=motion_targets_csv if args.enable_motion_multitask else None,
        use_preset=args.use_preset,
        vjepa_feature_dir=vjepa_feature_dir if args.enable_vjepa_align else None,
        vjepa_feature_dim=vjepa_feature_dim if args.enable_vjepa_align else 0,
    )

    model = TwoViewKDLitModule(
        teacher_ckpt=args.teacher_ckpt,
        teacher_type=args.teacher_type,
        front_backbone=args.front_backbone,
        top_backbone=args.top_backbone,
        proj_dim=args.proj_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        sgd_momentum=args.sgd_momentum,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        kd_alpha=args.kd_alpha,
        kd_temperature=args.kd_temperature,
        enable_motion_multitask=args.enable_motion_multitask,
        aux_motion_weight=args.aux_motion_weight,
        aux_onset_weight=args.aux_onset_weight,
        aux_severity_weight=args.aux_severity_weight,
        motion_targets_csv=motion_targets_csv if args.enable_motion_multitask else "",
        extract_motion_targets=args.extract_motion_targets,
        use_preset=args.use_preset,
        enable_vjepa_align=args.enable_vjepa_align,
        vjepa_feature_dir=vjepa_feature_dir if args.enable_vjepa_align else "",
        vjepa_feature_dim=vjepa_feature_dim if args.enable_vjepa_align else 0,
        vjepa_weight=args.vjepa_weight,
        data_dir=args.data_dir,
        img_size=args.img_size,
        video_frames=args.video_frames,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        include_dev_in_train=args.include_dev_in_train,
        dev_train_fraction=args.dev_train_fraction,
        seed=args.seed,
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        matmul_precision=args.matmul_precision,
        grad_clip_val=args.grad_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
        log_dir=args.log_dir,
        ckpt_dir=args.ckpt_dir,
    )

    logger = TensorBoardLogger(save_dir=args.log_dir, name="twoview_kd")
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
