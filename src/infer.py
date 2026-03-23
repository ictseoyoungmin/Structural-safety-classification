from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .data import build_test_loader
from .lit_modules import StudentLitModule
from .utils import as_device


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--student_ckpt", type=str, required=True)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--out_csv", type=str, default="submission.csv")
    p.add_argument("--temperature_json", type=str, default=None)
    return p


def load_temperature(path: str | None) -> float:
    if not path:
        return 1.0
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    t = float(obj.get("temperature", 1.0))
    return max(t, 1e-6)


@torch.no_grad()
def predict_probs(model: StudentLitModule, loader, device: str, temperature: float) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, np.ndarray] = {}
    for batch in tqdm(loader, desc="infer"):
        front = batch["front"].to(device)
        top = batch["top"].to(device)
        logits = model(front, top)
        logits = logits / temperature
        prob = F.softmax(logits, dim=-1).cpu().numpy()  # [:,0]=unstable, [:,1]=stable
        ids = batch["sample_id"]
        for i, sid in enumerate(ids):
            out[str(sid)] = prob[i]
    return out


def main() -> None:
    args = build_parser().parse_args()
    device = as_device(args.accelerator)
    temperature = load_temperature(args.temperature_json)

    model = StudentLitModule.load_from_checkpoint(args.student_ckpt, map_location="cpu")
    model.to(device)

    test_loader, _ = build_test_loader(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    id2p = predict_probs(model, test_loader, device, temperature)

    sample_path = os.path.join(args.data_dir, "sample_submission.csv")
    sub = pd.read_csv(sample_path)
    sub["id"] = sub["id"].astype(str)

    sub["unstable_prob"] = sub["id"].map(lambda x: float(id2p[str(x)][0]))
    sub["stable_prob"] = sub["id"].map(lambda x: float(id2p[str(x)][1]))
    sub.to_csv(args.out_csv, index=False)
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
