from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, log_loss


EPS = 1e-8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OOF temperature scaling + ensemble weight search")
    parser.add_argument("--oof_csvs", type=str, required=True, help="Comma-separated OOF csv paths")
    parser.add_argument("--test_csvs", type=str, required=True, help="Comma-separated test prediction csv paths")
    parser.add_argument("--model_names", type=str, default="", help="Comma-separated names matching csv lists")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--report_json", type=str, required=True)
    parser.add_argument("--max_iter", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    return parser


def parse_csv_list(arg: str) -> List[str]:
    values = [v.strip() for v in arg.split(",") if v.strip()]
    if not values:
        raise ValueError("At least one CSV path is required.")
    return values


def load_oof(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"id", "label", "unstable_prob", "stable_prob"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in OOF file {path}: {sorted(missing)}")
    df["id"] = df["id"].astype(str)
    df["label"] = df["label"].astype(int)
    return df[["id", "label", "unstable_prob", "stable_prob"]].copy()


def load_test(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"id", "unstable_prob", "stable_prob"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in test file {path}: {sorted(missing)}")
    df["id"] = df["id"].astype(str)
    return df[["id", "unstable_prob", "stable_prob"]].copy()


def normalize_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(probs.astype(np.float64), EPS, 1.0 - EPS)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs


def probs_to_logits(probs: np.ndarray) -> torch.Tensor:
    clipped = normalize_probs(probs)
    return torch.from_numpy(np.log(clipped)).float()


def apply_temperature_from_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(normalize_probs(probs))
    scaled = logits / max(temperature, EPS)
    scaled -= scaled.max(axis=1, keepdims=True)
    exp_scaled = np.exp(scaled)
    return normalize_probs(exp_scaled)


def optimize_temperatures_and_weights(oof_probs_list: List[np.ndarray], labels: np.ndarray, max_iter: int, lr: float):
    num_models = len(oof_probs_list)
    label_tensor = torch.from_numpy(labels).long()
    logits_list = [probs_to_logits(p) for p in oof_probs_list]

    log_t = torch.zeros(num_models, requires_grad=True)
    weight_logits = torch.zeros(num_models, requires_grad=True)
    optimizer = torch.optim.Adam([log_t, weight_logits], lr=lr)

    best = None
    best_loss = float("inf")
    patience = 40
    bad_steps = 0

    for _ in range(max_iter):
        optimizer.zero_grad()
        weights = torch.softmax(weight_logits, dim=0)
        mixture = 0.0
        for i, logits in enumerate(logits_list):
            temp = torch.exp(log_t[i]).clamp_min(1e-4)
            mixture = mixture + weights[i] * torch.softmax(logits / temp, dim=1)
        mixture = mixture.clamp(EPS, 1.0 - EPS)
        mixture = mixture / mixture.sum(dim=1, keepdim=True)
        loss = F.nll_loss(torch.log(mixture), label_tensor)
        loss.backward()
        optimizer.step()

        loss_value = float(loss.detach().cpu())
        if loss_value + 1e-8 < best_loss:
            best_loss = loss_value
            best = (
                torch.softmax(weight_logits.detach(), dim=0).cpu().numpy(),
                torch.exp(log_t.detach()).cpu().numpy(),
            )
            bad_steps = 0
        else:
            bad_steps += 1
            if bad_steps >= patience:
                break

    assert best is not None
    best_weights, best_temps = best
    return best_weights.astype(np.float64), best_temps.astype(np.float64), best_loss


def main() -> None:
    args = build_parser().parse_args()
    oof_paths = parse_csv_list(args.oof_csvs)
    test_paths = parse_csv_list(args.test_csvs)
    if len(oof_paths) != len(test_paths):
        raise ValueError("The number of OOF and test csv paths must match.")

    if args.model_names:
        model_names = parse_csv_list(args.model_names)
        if len(model_names) != len(oof_paths):
            raise ValueError("model_names length must match oof/test csv count.")
    else:
        model_names = [f"model_{i}" for i in range(len(oof_paths))]

    oof_frames = [load_oof(path).sort_values("id").reset_index(drop=True) for path in oof_paths]
    test_frames = [load_test(path).sort_values("id").reset_index(drop=True) for path in test_paths]

    base_ids = oof_frames[0]["id"].tolist()
    base_labels = oof_frames[0]["label"].to_numpy()
    for i, frame in enumerate(oof_frames[1:], start=1):
        if frame["id"].tolist() != base_ids:
            raise ValueError(f"OOF ids are misaligned for model index {i}.")
        if not np.array_equal(frame["label"].to_numpy(), base_labels):
            raise ValueError(f"OOF labels are misaligned for model index {i}.")

    test_ids = test_frames[0]["id"].tolist()
    for i, frame in enumerate(test_frames[1:], start=1):
        if frame["id"].tolist() != test_ids:
            raise ValueError(f"Test ids are misaligned for model index {i}.")

    oof_probs_list = [normalize_probs(frame[["unstable_prob", "stable_prob"]].to_numpy(dtype=np.float64)) for frame in oof_frames]
    test_probs_list = [normalize_probs(frame[["unstable_prob", "stable_prob"]].to_numpy(dtype=np.float64)) for frame in test_frames]

    base_oof = oof_probs_list[0]
    base_logloss = log_loss(base_labels, base_oof, labels=[0, 1])
    base_acc = accuracy_score(base_labels, np.argmax(base_oof, axis=1))

    weights, temperatures, opt_loss = optimize_temperatures_and_weights(
        oof_probs_list=oof_probs_list,
        labels=base_labels,
        max_iter=args.max_iter,
        lr=args.lr,
    )

    calibrated_oof_parts = []
    calibrated_test_parts = []
    model_reports = []
    for name, oof_path, test_path, oof_probs, test_probs, temp, weight in zip(
        model_names, oof_paths, test_paths, oof_probs_list, test_probs_list, temperatures, weights
    ):
        calibrated_oof = apply_temperature_from_probs(oof_probs, float(temp))
        calibrated_test = apply_temperature_from_probs(test_probs, float(temp))
        calibrated_oof_parts.append(calibrated_oof * float(weight))
        calibrated_test_parts.append(calibrated_test * float(weight))
        model_reports.append(
            {
                "name": name,
                "oof_csv": oof_path,
                "test_csv": test_path,
                "temperature": float(temp),
                "weight": float(weight),
                "pre_calibration_logloss": float(log_loss(base_labels, oof_probs, labels=[0, 1])),
                "post_calibration_logloss": float(log_loss(base_labels, calibrated_oof, labels=[0, 1])),
            }
        )

    ensemble_oof = np.sum(calibrated_oof_parts, axis=0)
    ensemble_test = np.sum(calibrated_test_parts, axis=0)
    ensemble_oof = normalize_probs(ensemble_oof)
    ensemble_test = normalize_probs(ensemble_test)

    out_df = pd.DataFrame(
        {
            "id": test_ids,
            "unstable_prob": ensemble_test[:, 0],
            "stable_prob": ensemble_test[:, 1],
        }
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    report = {
        "models": model_reports,
        "base_single_model_logloss": float(base_logloss),
        "base_single_model_acc": float(base_acc),
        "ensemble_oof_logloss": float(log_loss(base_labels, ensemble_oof, labels=[0, 1])),
        "ensemble_oof_acc": float(accuracy_score(base_labels, np.argmax(ensemble_oof, axis=1))),
        "optimized_objective": float(opt_loss),
        "out_csv": args.out_csv,
    }
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved calibrated ensemble submission: {args.out_csv}")
    print(f"Saved report: {args.report_json}")
    print(f"OOF logloss before: {base_logloss:.6f}")
    print(f"OOF logloss after: {report['ensemble_oof_logloss']:.6f}")


if __name__ == "__main__":
    main()
