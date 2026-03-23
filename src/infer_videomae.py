from __future__ import annotations

import argparse
import os
from typing import List

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .train_videomae import IMAGENET_MEAN, IMAGENET_STD, VideoMAELitModule
from .utils import as_device
from .video_utils import read_video_uniform_frames


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inference for Video-MAE binary classifier")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--model_ckpt", type=str, required=True)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--video_frames", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--out_csv", type=str, default="submission_videomae.csv")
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

    tchw = torch.stack([_preprocess_frame(f, img_size) for f in frames], dim=0)
    return tchw.permute(1, 0, 2, 3).contiguous()


class VideoTestDataset(Dataset):
    def __init__(self, data_dir: str, img_size: int, video_frames: int):
        self.data_dir = data_dir
        self.img_size = img_size
        self.video_frames = video_frames

        sample = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))
        self.ids: List[str] = sample["id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        sid = self.ids[idx]
        vpath = os.path.join(self.data_dir, "test", sid, "simulation.mp4")
        video = _load_video_tensor(vpath, self.video_frames, self.img_size)
        return {"video": video, "sample_id": sid}


@torch.no_grad()
def predict_probs(model: VideoMAELitModule, loader: DataLoader, device: str) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, np.ndarray] = {}
    for batch in tqdm(loader, desc="infer-videomae"):
        video = batch["video"].to(device)
        logits = model(video)
        prob = F.softmax(logits, dim=-1).cpu().numpy()  # [:,0]=unstable, [:,1]=stable
        ids = batch["sample_id"]
        for i, sid in enumerate(ids):
            out[str(sid)] = prob[i]
    return out


def main() -> None:
    args = build_parser().parse_args()
    device = as_device(args.accelerator)

    model = VideoMAELitModule.load_from_checkpoint(args.model_ckpt, map_location="cpu")
    model.to(device)

    ds = VideoTestDataset(args.data_dir, args.img_size, args.video_frames)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    id2p = predict_probs(model, dl, device)

    sub = pd.read_csv(os.path.join(args.data_dir, "sample_submission.csv"))
    sub["id"] = sub["id"].astype(str)
    sub["unstable_prob"] = sub["id"].map(lambda x: float(id2p[str(x)][0]))
    sub["stable_prob"] = sub["id"].map(lambda x: float(id2p[str(x)][1]))
    sub.to_csv(args.out_csv, index=False)
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
