from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from .data import StudentDataModule
from .lit_modules import StudentLitModule
from .utils import as_device


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--student_ckpt", type=str, required=True)
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--out_json", type=str, default="temperature.json")
    p.add_argument("--max_iter", type=int, default=50)
    return p


@torch.no_grad()
def collect_logits_labels(model: StudentLitModule, loader, device: str):
    model.eval()
    logits_all = []
    labels_all = []
    for batch in loader:
        front = batch["front"].to(device)
        top = batch["top"].to(device)
        y = batch["label"].to(device)
        logits = model(front, top)
        logits_all.append(logits.cpu())
        labels_all.append(y.cpu())
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)


def main() -> None:
    args = build_parser().parse_args()
    device = as_device(args.accelerator)

    model = StudentLitModule.load_from_checkpoint(args.student_ckpt, map_location="cpu")
    model.to(device)

    dm = StudentDataModule(
        data_dir=args.data_dir,
        img_size=args.img_size,
        video_frames=1,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_video=False,
    )
    dm.setup("fit")
    loader = dm.val_dataloader()

    logits, labels = collect_logits_labels(model, loader, device)

    # Learn temperature T>0 by optimizing logT
    logT = torch.zeros((), requires_grad=True, device=device)

    def nll():
        T = torch.exp(logT)
        return F.cross_entropy((logits.to(device) / T), labels.to(device))

    optim = torch.optim.LBFGS([logT], lr=0.1, max_iter=args.max_iter)

    def closure():
        optim.zero_grad()
        loss = nll()
        loss.backward()
        return loss

    optim.step(closure)

    T = float(torch.exp(logT).detach().cpu())
    out = {"temperature": T}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Saved temperature to {args.out_json}: T={T:.6f}")


if __name__ == "__main__":
    main()
