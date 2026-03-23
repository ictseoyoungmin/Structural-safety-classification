from __future__ import annotations

from typing import Optional

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import FrozenVideoExplainer, TwoViewStudent, VideoTeacher


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pred = torch.argmax(logits, dim=-1)
    return (pred == y).float().mean()


class TeacherLitModule(pl.LightningModule):
    """Teacher: front/top + train-only video."""

    def __init__(
        self,
        backbone: str = "convnext_small",
        fusion: str = "concat_diff_prod",
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        optimizer: str = "sgd",
        sgd_momentum: float = 0.9,
        dropout: float = 0.2,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = VideoTeacher(
            backbone=backbone,
            pretrained=True,
            fusion=fusion,  # type: ignore[arg-type]
            dropout=dropout,
        )

    def forward(self, front, top, video, has_video=None):
        return self.model(front, top, video, has_video)

    def training_step(self, batch, batch_idx):
        y = batch["label"]
        logits = self.model(batch["front"], batch["top"], batch["video"], batch["has_video"])
        loss = F.cross_entropy(logits, y, label_smoothing=self.hparams.label_smoothing)
        acc = accuracy_from_logits(logits, y)
        self.log("train_logloss", loss, prog_bar=False, on_step=True, on_epoch=True)
        self.log("train_acc", acc, prog_bar=False, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        y = batch["label"]
        logits = self.model(batch["front"], batch["top"], batch["video"], batch["has_video"])
        loss = F.cross_entropy(logits, y)
        acc = accuracy_from_logits(logits, y)
        self.log("val_logloss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return {"val_logloss": loss}

    def configure_optimizers(self):
        if str(self.hparams.optimizer).lower() == "sgd":
            opt = torch.optim.SGD(
                self.parameters(),
                lr=self.hparams.lr,
                momentum=float(self.hparams.sgd_momentum),
                nesterov=True,
                weight_decay=self.hparams.weight_decay,
            )
        else:
            opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.trainer.max_epochs))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


class StudentLitModule(pl.LightningModule):
    """Student: front/top only. Optional KD + motion multitask + latent alignment."""

    def __init__(
        self,
        backbone: str = "convnext_small",
        fusion: str = "concat_diff_prod",
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        optimizer: str = "sgd",
        sgd_momentum: float = 0.9,
        dropout: float = 0.2,
        label_smoothing: float = 0.0,
        teacher_ckpt: Optional[str] = None,
        kd_alpha: float = 0.7,
        kd_temperature: float = 2.0,
        enable_motion_multitask: bool = False,
        aux_motion_weight: float = 0.20,
        aux_onset_weight: float = 0.10,
        aux_severity_weight: float = 0.10,
        token_dim: int = 384,
        enable_latent_align: bool = False,
        latent_align_weight: float = 0.10,
        explainer_backbone: str = "vit_small_patch16_224",
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = TwoViewStudent(
            backbone=backbone,
            pretrained=True,
            fusion=fusion,  # type: ignore[arg-type]
            dropout=dropout,
            token_dim=token_dim,
        )

        self.enable_motion_multitask = bool(enable_motion_multitask)
        if self.enable_motion_multitask:
            d = self.model.fused_dim
            self.motion_reg = nn.Sequential(nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, 2))
            self.onset_head = nn.Sequential(nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, 4))
            self.severity_head = nn.Sequential(nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, 4))

        self.enable_latent_align = bool(enable_latent_align)
        self.video_explainer: Optional[FrozenVideoExplainer] = None
        if self.enable_latent_align:
            self.video_explainer = FrozenVideoExplainer(
                backbone=explainer_backbone,
                latent_dim=token_dim,
                pretrained=True,
            )

        self.teacher: Optional[VideoTeacher] = None
        if teacher_ckpt:
            teacher_module = TeacherLitModule.load_from_checkpoint(teacher_ckpt, map_location="cpu")
            self.teacher = teacher_module.model
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad = False

    def forward(self, front, top):
        return self.model(front, top)

    def _kd_loss(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        t = float(self.hparams.kd_temperature)
        s_logp = F.log_softmax(student_logits / t, dim=-1)
        t_p = F.softmax(teacher_logits / t, dim=-1)
        return F.kl_div(s_logp, t_p, reduction="batchmean") * (t * t)

    def _soft_main_loss(self, logits: torch.Tensor, y: torch.Tensor, soft_target: torch.Tensor) -> torch.Tensor:
        hard_unstable = (y == 0).float()
        p_unstable = torch.where(torch.isnan(soft_target), hard_unstable, soft_target).clamp(1e-4, 1.0 - 1e-4)
        target = torch.stack([p_unstable, 1.0 - p_unstable], dim=1)
        return -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()

    def _latent_align_loss(self, cls_tokens: torch.Tensor, video_latents: torch.Tensor) -> torch.Tensor:
        # cls_tokens: (N,2,D), video_latents: (N,T,D)
        s_sample = cls_tokens.mean(dim=1)
        v_sample = video_latents.mean(dim=1)
        loss_sample = F.mse_loss(s_sample, v_sample)

        s_dist = cls_tokens.reshape(-1, cls_tokens.size(-1))
        v_dist = video_latents.reshape(-1, video_latents.size(-1))
        loss_mean = F.mse_loss(s_dist.mean(dim=0), v_dist.mean(dim=0))
        loss_var = F.mse_loss(s_dist.var(dim=0, unbiased=False), v_dist.var(dim=0, unbiased=False))
        return loss_sample + loss_mean + loss_var

    def training_step(self, batch, batch_idx):
        y = batch["label"]
        fused, cls_tokens = self.model.extract_fused_and_cls(batch["front"], batch["top"])
        logits = self.model.head(fused)

        ce = F.cross_entropy(logits, y, label_smoothing=self.hparams.label_smoothing)
        main_loss = ce
        if self.enable_motion_multitask:
            main_loss = self._soft_main_loss(logits, y, batch["soft_target"])

        aux_motion = torch.zeros((), device=self.device)
        aux_onset = torch.zeros((), device=self.device)
        aux_severity = torch.zeros((), device=self.device)
        aux_latent = torch.zeros((), device=self.device)

        supervised_loss = main_loss
        if self.enable_motion_multitask:
            motion_tgt = torch.stack([batch["max_diff_first"], batch["mean_diff_prev"]], dim=1)
            valid_motion = ~torch.isnan(motion_tgt).any(dim=1)
            if bool(valid_motion.any()):
                pred = self.motion_reg(fused[valid_motion])
                tgt = motion_tgt[valid_motion]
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

            supervised_loss = (
                supervised_loss
                + float(self.hparams.aux_motion_weight) * aux_motion
                + float(self.hparams.aux_onset_weight) * aux_onset
                + float(self.hparams.aux_severity_weight) * aux_severity
            )

        if self.enable_latent_align and self.video_explainer is not None:
            has_video = batch["has_video"].to(self.device)
            if bool(has_video.any()):
                idx = has_video.nonzero(as_tuple=False).squeeze(1)
                video = batch["video"][idx]
                with torch.no_grad():
                    video_latent = self.video_explainer.encode_video(video)
                aux_latent = self._latent_align_loss(cls_tokens[idx], video_latent)
                supervised_loss = supervised_loss + float(self.hparams.latent_align_weight) * aux_latent

        loss = supervised_loss
        kd = torch.zeros((), device=self.device)
        if self.teacher is not None:
            has_video = batch["has_video"].to(self.device)
            if bool(has_video.any()):
                idx = has_video.nonzero(as_tuple=False).squeeze(1)
                with torch.no_grad():
                    t_logits = self.teacher(
                        batch["front"][idx],
                        batch["top"][idx],
                        batch["video"][idx],
                        has_video[idx],
                    )
                kd = self._kd_loss(logits[idx], t_logits)
                a = float(self.hparams.kd_alpha)
                loss = a * supervised_loss + (1.0 - a) * kd

        acc = accuracy_from_logits(logits, y)
        self.log("train_logloss", main_loss, prog_bar=False, on_step=True, on_epoch=True)
        self.log("train_acc", acc, prog_bar=False, on_step=False, on_epoch=True)
        if self.teacher is not None:
            self.log("train_kd", kd, prog_bar=False, on_step=True, on_epoch=True)
        if self.enable_motion_multitask:
            self.log("train_aux_motion", aux_motion, prog_bar=False, on_step=True, on_epoch=True)
            self.log("train_aux_onset", aux_onset, prog_bar=False, on_step=True, on_epoch=True)
            self.log("train_aux_severity", aux_severity, prog_bar=False, on_step=True, on_epoch=True)
        if self.enable_latent_align:
            self.log("train_aux_latent", aux_latent, prog_bar=False, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        y = batch["label"]
        logits = self.model(batch["front"], batch["top"])
        loss = F.cross_entropy(logits, y)
        acc = accuracy_from_logits(logits, y)
        self.log("val_logloss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return {"val_logloss": loss}

    def predict_step(self, batch, batch_idx, dataloader_idx: int = 0):
        logits = self.model(batch["front"], batch["top"])
        prob = F.softmax(logits, dim=-1)
        return {"prob": prob, "sample_id": batch["sample_id"]}

    def configure_optimizers(self):
        if str(self.hparams.optimizer).lower() == "sgd":
            opt = torch.optim.SGD(
                self.parameters(),
                lr=self.hparams.lr,
                momentum=float(self.hparams.sgd_momentum),
                nesterov=True,
                weight_decay=self.hparams.weight_decay,
            )
        else:
            opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.trainer.max_epochs))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}
