from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Dict, List

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.metrics import accuracy_score, log_loss
from tqdm import tqdm

from .data import (
    DEFAULT_VJEPA_FEATURE_DIRNAME,
    StudentFoldDataModule,
    build_source_label_folds,
    build_test_loader,
    extract_motion_targets,
    infer_feature_dim_from_dir,
    load_labeled_records,
)
from .train_twoview_kd import TwoViewKDLitModule, build_parser as build_base_parser
from .utils import as_device, seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = build_base_parser()
    parser.description = "Two-view KD cross-validation training with train+dev merge"
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--out_root", type=str, required=True)
    parser.add_argument("--experiment_name", type=str, default="twoview_kd_cv")
    parser.add_argument("--train_sources", type=str, default="train,dev")
    parser.add_argument("--fold_metrics_path", type=str, default="")
    parser.add_argument("--oof_path", type=str, default="")
    parser.add_argument("--submission_path", type=str, default="")
    parser.add_argument("--infer_batch_size", type=int, default=64)
    parser.add_argument("--infer_num_workers", type=int, default=4)
    return parser


@torch.no_grad()
def predict_loader(model: TwoViewKDLitModule, loader, device: str) -> List[Dict[str, object]]:
    model.eval()
    rows: List[Dict[str, object]] = []
    for batch in tqdm(loader, desc="predict", leave=False):
        front = batch["front"].to(device)
        top = batch["top"].to(device)
        logits = model(front, top)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        labels = batch["label"].cpu().numpy() if isinstance(batch["label"], torch.Tensor) else np.asarray(batch["label"])
        ids = batch["sample_id"]
        sources = batch["source_split"]
        for i in range(len(ids)):
            rows.append(
                {
                    "id": str(ids[i]),
                    "source_split": str(sources[i]),
                    "label": int(labels[i]),
                    "unstable_prob": float(probs[i][0]),
                    "stable_prob": float(probs[i][1]),
                }
            )
    return rows


def summarize_records(records) -> Dict[str, int]:
    counts = Counter(f"{r.source_split}_{r.label}" for r in records)
    return dict(sorted(counts.items()))


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)
    torch.set_float32_matmul_precision(args.matmul_precision)

    if not os.path.isfile(args.teacher_ckpt):
        raise FileNotFoundError(f"Teacher checkpoint not found: {args.teacher_ckpt}")

    os.makedirs(args.out_root, exist_ok=True)
    folds_root = os.path.join(args.out_root, "folds")
    os.makedirs(folds_root, exist_ok=True)
    test_pred_root = os.path.join(args.out_root, "test_fold_predictions")
    os.makedirs(test_pred_root, exist_ok=True)

    fold_metrics_path = args.fold_metrics_path or os.path.join(args.out_root, "fold_metrics.csv")
    oof_path = args.oof_path or os.path.join(args.out_root, "oof_predictions.csv")
    submission_path = args.submission_path or os.path.join(args.out_root, "submission_twoview_kd_cv.csv")
    split_manifest_path = os.path.join(args.out_root, "fold_assignments.csv")
    split_summary_path = os.path.join(args.out_root, "fold_summaries.json")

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

    train_sources = [s.strip() for s in args.train_sources.split(",") if s.strip()]
    records = load_labeled_records(args.data_dir, splits=train_sources)
    folds = build_source_label_folds(records, n_splits=args.n_folds, seed=args.seed)

    manifest_rows: List[Dict[str, object]] = []
    fold_summaries: List[Dict[str, object]] = []
    for fold_index, (_, val_idx) in enumerate(folds):
        val_idx_set = set(int(i) for i in val_idx.tolist())
        for i, record in enumerate(records):
            manifest_rows.append(
                {
                    "id": record.sample_id,
                    "source_split": record.source_split,
                    "label": int(record.label),
                    "fold": fold_index if i in val_idx_set else -1,
                    "is_val": int(i in val_idx_set),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(split_manifest_path, index=False)

    strategy = "auto"
    if int(args.devices) > 1 and args.accelerator != "cpu":
        strategy = "ddp_find_unused_parameters_true"

    prediction_device = as_device(args.accelerator)
    test_loader, _ = build_test_loader(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.infer_batch_size,
        num_workers=args.infer_num_workers,
        use_preset=args.use_preset,
    )

    oof_rows: List[Dict[str, object]] = []
    test_frames: List[pd.DataFrame] = []
    fold_metrics: List[Dict[str, object]] = []

    for fold_index, (train_idx, val_idx) in enumerate(folds):
        train_records = [records[int(i)] for i in train_idx]
        val_records = [records[int(i)] for i in val_idx]
        train_summary = summarize_records(train_records)
        val_summary = summarize_records(val_records)
        fold_summaries.append(
            {
                "fold": fold_index,
                "train_size": len(train_records),
                "val_size": len(val_records),
                "train_counts": train_summary,
                "val_counts": val_summary,
            }
        )
        print(f"[FOLD {fold_index}] train={len(train_records)} val={len(val_records)}")
        print(f"[FOLD {fold_index}] train_counts={train_summary}")
        print(f"[FOLD {fold_index}] val_counts={val_summary}")

        fold_root = os.path.join(folds_root, f"fold_{fold_index}")
        log_dir = os.path.join(fold_root, "logs")
        ckpt_dir = os.path.join(fold_root, "checkpoints")
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)

        dm = StudentFoldDataModule(
            train_records=train_records,
            val_records=val_records,
            img_size=args.img_size,
            video_frames=args.video_frames,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_video=True,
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
            seed=args.seed,
            max_epochs=args.max_epochs,
            accelerator=args.accelerator,
            devices=args.devices,
            precision=args.precision,
            matmul_precision=args.matmul_precision,
            grad_clip_val=args.grad_clip_val,
            accumulate_grad_batches=args.accumulate_grad_batches,
            log_dir=log_dir,
            ckpt_dir=ckpt_dir,
            fold_index=fold_index,
            n_folds=args.n_folds,
            train_sources=args.train_sources,
        )

        logger = TensorBoardLogger(save_dir=log_dir, name="twoview_kd_cv")
        ckpt = ModelCheckpoint(
            dirpath=ckpt_dir,
            monitor="val_logloss",
            mode="min",
            save_top_k=1,
            filename=f"fold{fold_index}-epoch{{epoch:02d}}-val_logloss{{val_logloss:.5f}}",
            save_last=False,
        )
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

        best_ckpt = ckpt.best_model_path
        if not best_ckpt:
            raise RuntimeError(f"No best checkpoint saved for fold {fold_index}")

        best_model = TwoViewKDLitModule.load_from_checkpoint(best_ckpt, map_location="cpu")
        best_model.to(prediction_device)

        dm.setup("fit")
        val_rows = predict_loader(best_model, dm.val_dataloader(), prediction_device)
        val_df = pd.DataFrame(val_rows)
        val_loss = log_loss(val_df["label"].to_numpy(), val_df[["unstable_prob", "stable_prob"]].to_numpy(), labels=[0, 1])
        val_acc = accuracy_score(val_df["label"].to_numpy(), np.argmax(val_df[["unstable_prob", "stable_prob"]].to_numpy(), axis=1))

        val_df["fold"] = fold_index
        oof_rows.extend(val_df.to_dict("records"))

        test_rows = predict_loader(best_model, test_loader, prediction_device)
        test_df = pd.DataFrame(test_rows)[["id", "unstable_prob", "stable_prob"]].copy()
        test_df.to_csv(os.path.join(test_pred_root, f"fold_{fold_index}.csv"), index=False)
        test_frames.append(test_df.sort_values("id").reset_index(drop=True))

        fold_metrics.append(
            {
                "fold": fold_index,
                "best_ckpt": best_ckpt,
                "val_logloss": float(val_loss),
                "val_acc": float(val_acc),
                "train_size": len(train_records),
                "val_size": len(val_records),
                "train_counts": json.dumps(train_summary, sort_keys=True),
                "val_counts": json.dumps(val_summary, sort_keys=True),
            }
        )
        print(f"[FOLD {fold_index}] best_ckpt={best_ckpt}")
        print(f"[FOLD {fold_index}] val_logloss={val_loss:.6f} val_acc={val_acc:.6f}")

    with open(split_summary_path, "w", encoding="utf-8") as f:
        json.dump(fold_summaries, f, indent=2)

    oof_df = pd.DataFrame(oof_rows).sort_values(["source_split", "id"]).reset_index(drop=True)
    oof_df.to_csv(oof_path, index=False)
    pd.DataFrame(fold_metrics).to_csv(fold_metrics_path, index=False)

    ensemble_df = test_frames[0][["id"]].copy()
    ensemble_df["unstable_prob"] = 0.0
    ensemble_df["stable_prob"] = 0.0
    for fold_df in test_frames:
        if fold_df["id"].tolist() != ensemble_df["id"].tolist():
            raise RuntimeError("Fold test prediction ids are misaligned.")
        ensemble_df["unstable_prob"] += fold_df["unstable_prob"]
        ensemble_df["stable_prob"] += fold_df["stable_prob"]
    ensemble_df["unstable_prob"] /= len(test_frames)
    ensemble_df["stable_prob"] /= len(test_frames)

    sample_submission = pd.read_csv(os.path.join(args.data_dir, "sample_submission.csv"))
    sample_submission["id"] = sample_submission["id"].astype(str)
    pred_map = {row["id"]: (row["unstable_prob"], row["stable_prob"]) for _, row in ensemble_df.iterrows()}
    sample_submission["unstable_prob"] = sample_submission["id"].map(lambda x: float(pred_map[str(x)][0]))
    sample_submission["stable_prob"] = sample_submission["id"].map(lambda x: float(pred_map[str(x)][1]))
    sample_submission.to_csv(submission_path, index=False)

    oof_logloss = log_loss(oof_df["label"].to_numpy(), oof_df[["unstable_prob", "stable_prob"]].to_numpy(), labels=[0, 1])
    oof_acc = accuracy_score(oof_df["label"].to_numpy(), np.argmax(oof_df[["unstable_prob", "stable_prob"]].to_numpy(), axis=1))
    summary = {
        "n_folds": int(args.n_folds),
        "train_sources": args.train_sources,
        "oof_logloss": float(oof_logloss),
        "oof_acc": float(oof_acc),
        "fold_metrics_path": fold_metrics_path,
        "oof_path": oof_path,
        "submission_path": submission_path,
    }
    with open(os.path.join(args.out_root, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"OOF logloss: {oof_logloss:.6f}")
    print(f"OOF acc: {oof_acc:.6f}")
    print(f"Saved fold metrics: {fold_metrics_path}")
    print(f"Saved OOF predictions: {oof_path}")
    print(f"Saved submission: {submission_path}")


if __name__ == "__main__":
    main()
