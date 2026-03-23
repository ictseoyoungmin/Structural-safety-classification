from __future__ import annotations

import argparse
import os

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from .data import StudentDataModule, extract_motion_targets
from .lit_modules import StudentLitModule
from .utils import seed_everything


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--backbone", type=str, default="convnext_small")
    p.add_argument("--fusion", type=str, default="concat_diff_prod")
    p.add_argument("--token_dim", type=int, default=384)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--video_frames", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw"])
    p.add_argument("--sgd_momentum", type=float, default=0.9)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--max_epochs", type=int, default=20)
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--precision", type=str, default="32-true")
    p.add_argument("--matmul_precision", type=str, default="high", choices=["medium", "high", "highest"])
    p.add_argument("--grad_clip_val", type=float, default=1.0)
    p.add_argument("--accumulate_grad_batches", type=int, default=1)
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints_student")
    # distillation
    p.add_argument("--teacher_ckpt", type=str, default=None)
    p.add_argument("--kd_alpha", type=float, default=0.7)
    p.add_argument("--kd_temperature", type=float, default=2.0)
    # video -> soft target + student multitask (no teacher needed)
    p.add_argument("--enable_motion_multitask", action="store_true")
    p.add_argument("--motion_targets_csv", type=str, default=None)
    p.add_argument("--extract_motion_targets", action="store_true")
    p.add_argument("--aux_motion_weight", type=float, default=0.20)
    p.add_argument("--aux_onset_weight", type=float, default=0.10)
    p.add_argument("--aux_severity_weight", type=float, default=0.10)
    p.add_argument("--enable_latent_align", action="store_true")
    p.add_argument("--latent_align_weight", type=float, default=0.10)
    p.add_argument("--explainer_backbone", type=str, default="vit_small_patch16_224")
    return p


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)
    torch.set_float32_matmul_precision(args.matmul_precision)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    motion_targets_csv = args.motion_targets_csv or os.path.join(args.data_dir, "motion_targets.csv")
    if args.enable_motion_multitask and args.extract_motion_targets:
        print(f"Extracting motion targets to: {motion_targets_csv}")
        extract_motion_targets(args.data_dir, motion_targets_csv)
    use_video = (args.teacher_ckpt is not None) or bool(args.enable_latent_align)

    dm = StudentDataModule(
        data_dir=args.data_dir,
        img_size=args.img_size,
        video_frames=args.video_frames,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_video=use_video,
        motion_targets_csv=motion_targets_csv if args.enable_motion_multitask else None,
    )

    model = StudentLitModule(
        backbone=args.backbone,
        fusion=args.fusion,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        sgd_momentum=args.sgd_momentum,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        token_dim=args.token_dim,
        teacher_ckpt=args.teacher_ckpt,
        kd_alpha=args.kd_alpha,
        kd_temperature=args.kd_temperature,
        enable_motion_multitask=args.enable_motion_multitask,
        aux_motion_weight=args.aux_motion_weight,
        aux_onset_weight=args.aux_onset_weight,
        aux_severity_weight=args.aux_severity_weight,
        enable_latent_align=args.enable_latent_align,
        latent_align_weight=args.latent_align_weight,
        explainer_backbone=args.explainer_backbone,
    )

    logger = TensorBoardLogger(save_dir=args.log_dir, name="student")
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
