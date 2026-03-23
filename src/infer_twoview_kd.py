from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .data import build_test_loader
from .train_twoview_kd import TwoViewKDLitModule
from .utils import as_device


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inference for two-view KD student")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--student_ckpt", type=str, required=True)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--use_preset", action="store_true")
    p.add_argument("--out_csv", type=str, default="submission_twoview_kd.csv")
    return p


@torch.no_grad()
def predict_probs(model: TwoViewKDLitModule, loader, device: str) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, np.ndarray] = {}
    for batch in tqdm(loader, desc="infer-twoview-kd"):
        front = batch["front"].to(device)
        top = batch["top"].to(device)
        logits = model(front, top)
        prob = F.softmax(logits, dim=-1).cpu().numpy()
        ids = batch["sample_id"]
        for i, sid in enumerate(ids):
            out[str(sid)] = prob[i]
    return out


def main() -> None:
    args = build_parser().parse_args()
    device = as_device(args.accelerator)

    model = TwoViewKDLitModule.load_from_checkpoint(args.student_ckpt, map_location="cpu")
    model.to(device)
    use_preset = bool(args.use_preset or getattr(model.hparams, "use_preset", False))

    test_loader, _ = build_test_loader(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_preset=use_preset,
    )

    id2p = predict_probs(model, test_loader, device)

    sample_path = os.path.join(args.data_dir, "sample_submission.csv")
    sub = pd.read_csv(sample_path)
    sub["id"] = sub["id"].astype(str)
    sub["unstable_prob"] = sub["id"].map(lambda x: float(id2p[str(x)][0]))
    sub["stable_prob"] = sub["id"].map(lambda x: float(id2p[str(x)][1]))
    sub.to_csv(args.out_csv, index=False)
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
