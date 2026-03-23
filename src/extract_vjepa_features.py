from __future__ import annotations

import argparse
import inspect
import json
import os
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModel

from .train_videomae import _load_video_tensor


DEFAULT_VJEPA_FEATURE_DIRNAME = "vjepa_features"


@dataclass(frozen=True)
class VideoRecord:
    sample_id: str
    video_path: str


class VideoFeatureDataset(Dataset):
    def __init__(self, records: List[VideoRecord], img_size: int, video_frames: int):
        self.records = records
        self.img_size = int(img_size)
        self.video_frames = int(video_frames)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        video = _load_video_tensor(record.video_path, self.video_frames, self.img_size)
        return {"video": video, "sample_id": record.sample_id}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract cached V-JEPA features from train simulation videos")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--video_frames", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--use_amp", action="store_true")
    return parser


def load_train_video_records(data_dir: str) -> List[VideoRecord]:
    df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    df["id"] = df["id"].astype(str)
    records: List[VideoRecord] = []
    for sample_id in df["id"].tolist():
        video_path = os.path.join(data_dir, "train", sample_id, "simulation.mp4")
        if os.path.isfile(video_path):
            records.append(VideoRecord(sample_id=sample_id, video_path=video_path))
    return records


def resolve_device(accelerator: str) -> torch.device:
    acc = str(accelerator).lower()
    if acc in ("gpu", "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("--accelerator gpu/cuda was requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if acc == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--accelerator mps was requested but MPS is not available.")
        return torch.device("mps")
    if acc == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def log_device_info(device: torch.device, model: torch.nn.Module, args: argparse.Namespace) -> None:
    print(f"[INFO] Requested accelerator: {args.accelerator}")
    print(f"[INFO] Resolved device: {device}")
    print(f"[INFO] torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"[INFO] batch_size={args.batch_size} num_workers={args.num_workers} use_amp={args.use_amp}")
    if device.type == "cuda":
        print(f"[INFO] CUDA device count: {torch.cuda.device_count()}")
        print(f"[INFO] CUDA device name: {torch.cuda.get_device_name(device)}")
        print(f"[INFO] CUDA capability: {torch.cuda.get_device_capability(device)}")
        print(f"[INFO] CUDA current device index: {torch.cuda.current_device()}")
    try:
        first_param = next(model.parameters())
        print(f"[INFO] Model parameter device: {first_param.device}")
        print(f"[INFO] Model parameter dtype: {first_param.dtype}")
    except StopIteration:
        print("[INFO] Model has no parameters.")


def raise_actionable_vjepa_error(model_name: str, original_error: Exception) -> None:
    message = str(original_error)
    if "vjepa2" not in message:
        raise original_error

    config = None
    try:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    except Exception:
        try:
            cfg_path = hf_hub_download(model_name, "config.json")
            with open(cfg_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except Exception:
            config = None

    required_version = None
    if isinstance(config, dict):
        required_version = config.get("transformers_version")
    elif config is not None:
        required_version = getattr(config, "transformers_version", None)

    extra = f" The checkpoint declares transformers_version={required_version}." if required_version else ""
    raise RuntimeError(
        f"Failed to load '{model_name}' because the installed transformers package does not support model_type='vjepa2'."
        f"{extra} Upgrade transformers in the project environment to a version that includes VJEPA2Model, "
        "or use a V-JEPA checkpoint that can be loaded by the current library stack."
    ) from original_error


def build_model(model_name: str, trust_remote_code: bool) -> torch.nn.Module:
    try:
        return AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    except Exception as e:
        raise_actionable_vjepa_error(model_name, e)


def _extract_feature_from_output(output) -> torch.Tensor:
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        tensor = output.pooler_output
    elif hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        tensor = output.last_hidden_state.mean(dim=1)
    elif isinstance(output, (tuple, list)) and len(output) > 0:
        tensor = output[0]
        if tensor.ndim > 2:
            tensor = tensor.mean(dim=1)
    elif torch.is_tensor(output):
        tensor = output
        if tensor.ndim > 2:
            tensor = tensor.mean(dim=1)
    else:
        raise RuntimeError("Unsupported V-JEPA output structure for feature extraction.")

    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim > 2:
        tensor = tensor.flatten(start_dim=1)
    return tensor


def forward_model(model: torch.nn.Module, video: torch.Tensor):
    candidates = [{"pixel_values": video}, {"video": video}, {"videos": video}]
    try:
        signature = inspect.signature(model.forward)
    except (TypeError, ValueError):
        signature = None

    for kwargs in candidates:
        try:
            if signature is None or any(name in signature.parameters for name in kwargs.keys()):
                return model(**kwargs)
        except TypeError:
            continue
        except Exception:
            continue

    try:
        return model(video)
    except Exception as e:
        raise RuntimeError(
            "Failed to run the V-JEPA model forward pass. Try a compatible model name/path or update the loading logic for that checkpoint."
        ) from e


def main() -> None:
    args = build_parser().parse_args()
    out_dir = args.out_dir or os.path.join(args.data_dir, DEFAULT_VJEPA_FEATURE_DIRNAME)
    os.makedirs(out_dir, exist_ok=True)

    records = load_train_video_records(args.data_dir)
    if not records:
        raise RuntimeError("No train videos found under train/*/simulation.mp4")

    pending = []
    for record in records:
        out_path = os.path.join(out_dir, f"{record.sample_id}.npy")
        if args.overwrite or not os.path.isfile(out_path):
            pending.append(record)

    if not pending:
        print(f"All V-JEPA features already exist under: {out_dir}")
        return

    device = resolve_device(args.accelerator)
    model = build_model(args.model_name, trust_remote_code=args.trust_remote_code)
    model.to(device)
    model.eval()
    log_device_info(device, model, args)

    use_pin_memory = device.type == "cuda"
    dataset = VideoFeatureDataset(pending, img_size=args.img_size, video_frames=args.video_frames)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_pin_memory,
    )

    feature_dim = None
    amp_enabled = bool(args.use_amp and device.type == "cuda")
    with torch.no_grad():
        for batch in tqdm(loader, desc="extract-vjepa"):
            video = batch["video"].to(device, non_blocking=use_pin_memory)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                output = forward_model(model, video)
            feature = _extract_feature_from_output(output).detach().cpu().numpy().astype(np.float32)
            for sample_id, feat in zip(batch["sample_id"], feature):
                if feature_dim is None:
                    feature_dim = int(feat.reshape(-1).shape[0])
                np.save(os.path.join(out_dir, f"{sample_id}.npy"), feat.reshape(-1))

    metadata = {
        "model_name": args.model_name,
        "img_size": int(args.img_size),
        "video_frames": int(args.video_frames),
        "feature_dim": int(feature_dim or 0),
        "count": len(records),
        "device": str(device),
        "use_amp": amp_enabled,
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved V-JEPA features to: {out_dir}")
    print(f"Metadata: {metadata}")


if __name__ == "__main__":
    main()
