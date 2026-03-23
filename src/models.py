from __future__ import annotations

from typing import Literal, Optional
import warnings

import torch
import torch.nn as nn
import timm


FusionType = Literal["concat", "concat_diff_prod", "cross_attention"]


class ImageEncoder(nn.Module):
    """timm wrapper exposing token-level and pooled features."""

    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        self.model = self._create_backbone_safe(backbone, pretrained)
        self.dim = self._infer_dim()

    def _infer_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            tokens = self.forward_tokens(dummy)
            return int(tokens.shape[-1])

    @staticmethod
    def _create_backbone_safe(backbone: str, pretrained: bool) -> nn.Module:
        """Create token-preserving backbones with practical fallbacks."""

        def _try(pre: bool, with_pool_kw: bool) -> nn.Module:
            kwargs = {"num_classes": 0}
            if with_pool_kw:
                kwargs["global_pool"] = ""
            return timm.create_model(backbone, pretrained=pre, **kwargs)

        if not pretrained:
            try:
                return _try(False, True)
            except TypeError:
                return _try(False, False)

        try:
            return _try(True, True)
        except TypeError:
            return _try(True, False)
        except RuntimeError as e:
            msg = str(e)
            if (
                "Missing key(s) in state_dict" in msg
                and "fc_norm" in msg
                and "Unexpected key(s) in state_dict" in msg
                and "norm.weight" in msg
            ):
                try:
                    warnings.warn(
                        f"Backbone '{backbone}' has pretrained key mismatch. "
                        "Retrying with timm default pooling."
                    )
                    return timm.create_model(backbone, pretrained=True, num_classes=0)
                except Exception:
                    warnings.warn(
                        f"Backbone '{backbone}' pretrained retry failed. "
                        "Using random initialization."
                    )
                    try:
                        return _try(False, True)
                    except TypeError:
                        return _try(False, False)

            if "Invalid pretrained tag" in msg and "." in backbone:
                arch = backbone.split(".", 1)[0]
                try:
                    warnings.warn(
                        f"Backbone '{backbone}' tag unsupported in current timm. "
                        f"Falling back to '{arch}' with pretrained=True."
                    )
                    try:
                        return timm.create_model(arch, pretrained=True, num_classes=0, global_pool="")
                    except TypeError:
                        return timm.create_model(arch, pretrained=True, num_classes=0)
                except Exception:
                    warnings.warn(
                        f"Backbone '{backbone}' fallback to '{arch}' failed. "
                        "Using random initialization."
                    )
                    try:
                        return timm.create_model(arch, pretrained=False, num_classes=0, global_pool="")
                    except TypeError:
                        return timm.create_model(arch, pretrained=False, num_classes=0)

            if "No pretrained weights exist" in msg:
                warnings.warn(
                    f"No pretrained weights for '{backbone}' in current timm. "
                    "Using random initialization."
                )
                try:
                    return _try(False, True)
                except TypeError:
                    return _try(False, False)
            raise

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "forward_features"):
            feat = self.model.forward_features(x)
        else:
            feat = self.model(x)

        if feat.ndim == 4:
            # CNN-style map: (B,C,H,W) -> tokens (B,HW,C)
            return feat.flatten(2).transpose(1, 2)
        if feat.ndim == 3:
            # Transformer tokens: (B,N,C)
            return feat
        if feat.ndim == 2:
            # Already pooled: (B,C) -> single token
            return feat.unsqueeze(1)
        raise RuntimeError(f"Unsupported encoder feature shape: {tuple(feat.shape)}")

    def encode_pooled(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_tokens(x)
        return tokens.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_pooled(x)


class ViewTokenizer(nn.Module):
    """Adds a learnable cls token and performs one self-attention refinement."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = tokens.size(0)
        cls = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x[:, 0], x


class CrossViewFusion(nn.Module):
    """Cross-attention between front/top token sequences (cls token included)."""

    def __init__(self, dim: int, num_heads: int = 8, layers: int = 1, mlp_ratio: float = 2.0):
        super().__init__()
        self.layers = int(max(1, layers))
        hidden = int(dim * mlp_ratio)

        self.norm_f_q = nn.ModuleList([nn.LayerNorm(dim) for _ in range(self.layers)])
        self.norm_t_q = nn.ModuleList([nn.LayerNorm(dim) for _ in range(self.layers)])
        self.attn_f = nn.ModuleList(
            [nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True) for _ in range(self.layers)]
        )
        self.attn_t = nn.ModuleList(
            [nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True) for _ in range(self.layers)]
        )

        self.norm_f_ffn = nn.ModuleList([nn.LayerNorm(dim) for _ in range(self.layers)])
        self.norm_t_ffn = nn.ModuleList([nn.LayerNorm(dim) for _ in range(self.layers)])
        self.ffn_f = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)) for _ in range(self.layers)]
        )
        self.ffn_t = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)) for _ in range(self.layers)]
        )

    def forward(self, seq_front: torch.Tensor, seq_top: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sf = seq_front
        st = seq_top
        for i in range(self.layers):
            nf = self.norm_f_q[i](sf)
            nt = self.norm_t_q[i](st)

            sf = sf + self.attn_f[i](nf, nt, nt, need_weights=False)[0]
            st = st + self.attn_t[i](nt, nf, nf, need_weights=False)[0]

            sf = sf + self.ffn_f[i](self.norm_f_ffn[i](sf))
            st = st + self.ffn_t[i](self.norm_t_ffn[i](st))

        cls_front = sf[:, 0]
        cls_top = st[:, 0]
        fused = torch.cat([cls_front, cls_top], dim=-1)
        cls_tokens = torch.stack([cls_front, cls_top], dim=1)
        return fused, cls_tokens


def fuse_two_view(f: torch.Tensor, t: torch.Tensor, fusion: FusionType) -> torch.Tensor:
    if fusion == "concat":
        return torch.cat([f, t], dim=-1)
    if fusion == "concat_diff_prod":
        return torch.cat([f, t, (f - t).abs(), (f * t)], dim=-1)
    raise ValueError("cross_attention fusion is handled by CrossViewFusion module")


class TwoViewStudent(nn.Module):
    """Submission model with split front/top encoders and cls-token latent fusion."""

    def __init__(
        self,
        backbone: str = "convnext_small",
        pretrained: bool = True,
        fusion: FusionType = "concat_diff_prod",
        dropout: float = 0.2,
        num_classes: int = 2,
        token_dim: int = 384,
        num_heads: int = 8,
        cross_layers: int = 1,
    ):
        super().__init__()
        self.fusion = fusion

        self.front_encoder = ImageEncoder(backbone, pretrained=pretrained)
        self.top_encoder = ImageEncoder(backbone, pretrained=pretrained)

        self.front_proj = nn.Linear(self.front_encoder.dim, token_dim)
        self.top_proj = nn.Linear(self.top_encoder.dim, token_dim)

        self.front_tokenizer = ViewTokenizer(token_dim, num_heads=num_heads)
        self.top_tokenizer = ViewTokenizer(token_dim, num_heads=num_heads)

        self.cross_fusion: Optional[CrossViewFusion]
        if fusion == "cross_attention":
            self.cross_fusion = CrossViewFusion(token_dim, num_heads=num_heads, layers=cross_layers)
            fused_dim = token_dim * 2
        else:
            self.cross_fusion = None
            fused_dim = token_dim * (2 if fusion == "concat" else 4)

        self.fused_dim = fused_dim
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def _encode_view(
        self,
        x: torch.Tensor,
        encoder: ImageEncoder,
        projector: nn.Linear,
        tokenizer: ViewTokenizer,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = encoder.forward_tokens(x)
        tokens = projector(tokens)
        cls, seq = tokenizer(tokens)
        return cls, seq

    def extract_fused_and_cls(self, front: torch.Tensor, top: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls_f, seq_f = self._encode_view(front, self.front_encoder, self.front_proj, self.front_tokenizer)
        cls_t, seq_t = self._encode_view(top, self.top_encoder, self.top_proj, self.top_tokenizer)

        if self.fusion == "cross_attention":
            assert self.cross_fusion is not None
            fused, cls_tokens = self.cross_fusion(seq_f, seq_t)
            return fused, cls_tokens

        fused = fuse_two_view(cls_f, cls_t, self.fusion)
        cls_tokens = torch.stack([cls_f, cls_t], dim=1)
        return fused, cls_tokens

    def extract_fused(self, front: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        return self.extract_fused_and_cls(front, top)[0]

    def forward(self, front: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        z = self.extract_fused(front, top)
        return self.head(z)


class TemporalAttentionPool(nn.Module):
    """Learnable attention pooling over frame features."""

    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        h = min(hidden, dim)
        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, h),
            nn.GELU(),
            nn.Linear(h, 1),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        s = self.score(x).squeeze(-1)
        if mask is not None:
            s = s.masked_fill(~mask, -1e4)
        w = torch.softmax(s, dim=1)
        return (x * w.unsqueeze(-1)).sum(dim=1)


class VideoTeacher(nn.Module):
    """Teacher model: split front/top encoders + train-only video frames."""

    def __init__(
        self,
        backbone: str = "convnext_small",
        pretrained: bool = True,
        fusion: FusionType = "concat_diff_prod",
        dropout: float = 0.2,
        num_classes: int = 2,
    ):
        super().__init__()
        self.front_encoder = ImageEncoder(backbone, pretrained=pretrained)
        self.top_encoder = ImageEncoder(backbone, pretrained=pretrained)
        self.video_encoder = ImageEncoder(backbone, pretrained=pretrained)
        self.fusion = fusion

        d = self.front_encoder.dim
        self.pool = TemporalAttentionPool(d)

        fused_two = d * (2 if fusion == "concat" else 4 if fusion == "concat_diff_prod" else 2)
        fused_dim = fused_two + d

        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(
        self,
        front: torch.Tensor,
        top: torch.Tensor,
        video: torch.Tensor,
        has_video: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        f = self.front_encoder(front)
        t = self.top_encoder(top)

        if self.fusion == "cross_attention":
            # Teacher keeps simple fusion to avoid extra memory overhead.
            z2 = torch.cat([f, t], dim=-1)
        else:
            z2 = fuse_two_view(f, t, self.fusion)

        bsz, frames, ch, h, w = video.shape
        vf = self.video_encoder(video.view(bsz * frames, ch, h, w)).view(bsz, frames, -1)
        v = self.pool(vf)

        if has_video is not None:
            v = v * has_video.float().unsqueeze(-1)

        z = torch.cat([z2, v], dim=-1)
        return self.head(z)


class FrozenVideoExplainer(nn.Module):
    """Frozen explainer encoder for video latent distribution alignment."""

    def __init__(self, backbone: str = "vit_small_patch16_224", latent_dim: int = 384, pretrained: bool = True):
        super().__init__()
        self.encoder = ImageEncoder(backbone, pretrained=pretrained)
        self.proj = nn.Linear(self.encoder.dim, latent_dim)

        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        # video: (B,T,C,H,W) -> (B,T,D)
        bsz, frames, ch, h, w = video.shape
        pooled = self.encoder(video.view(bsz * frames, ch, h, w)).view(bsz, frames, -1)
        return self.proj(pooled)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        return self.encode_video(video)
