from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import pytorch_lightning as pl
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

from .transforms import build_eval_transform, build_train_replay_transform
from .utils import LABEL_MAP
from .video_utils import read_video_uniform_frames

# Optional dependency from baseline physics solution.
try:
    from src_baseline.physics_solution.checkerboard_rectification import (
        CheckerboardTopNormConfig,
        CheckerboardTopNormalizer,
    )
except Exception:
    CheckerboardTopNormConfig = None
    CheckerboardTopNormalizer = None


@dataclass(frozen=True)
class Record:
    sample_id: str
    front_path: str
    top_path: str
    video_path: Optional[str]
    label: Optional[int]  # 0=unstable, 1=stable; None for test
    source_split: str  # 'train' | 'dev' | 'test'


@dataclass(frozen=True)
class MotionExtractionConfig:
    resize: Tuple[int, int] = (64, 64)
    thr_low: float = 2.0
    thr_mid: float = 5.0
    thr_high: float = 10.0


DEFAULT_VJEPA_FEATURE_DIRNAME = "vjepa_features"


def _first_hit(arr: np.ndarray, thr: float) -> int:
    idx = np.where(arr > thr)[0]
    return int(idx[0] + 1) if len(idx) else -1


def _severity_bucket(max_diff_first: float) -> int:
    if max_diff_first < 2.0:
        return 0
    if max_diff_first < 5.0:
        return 1
    if max_diff_first < 10.0:
        return 2
    return 3


def _onset_bucket(first_move_thr2: int, first_move_thr5: int) -> int:
    onset = first_move_thr5 if first_move_thr5 >= 0 else first_move_thr2
    if onset < 0:
        return 3
    if onset < 10:
        return 0
    if onset < 20:
        return 1
    return 2


def _soft_target_from_motion(label_int: int, max_diff_first: float, mean_diff_prev: float) -> float:
    motion_score = 0.65 * min(max_diff_first / 10.0, 1.5) + 0.35 * min(mean_diff_prev / 0.15, 1.5)
    motion_score = min(max(motion_score, 0.0), 1.5)
    if label_int == 1:
        return float(np.clip(0.02 + 0.10 * min(motion_score, 1.0), 0.02, 0.15))
    return float(np.clip(0.65 + 0.30 * min(motion_score, 1.0), 0.65, 0.98))


def extract_motion_targets(
    data_dir: str,
    out_csv: str,
    cfg: MotionExtractionConfig | None = None,
) -> pd.DataFrame:
    cfg = cfg or MotionExtractionConfig()
    data_root = os.path.abspath(data_dir)
    train_df = pd.read_csv(os.path.join(data_root, "train.csv"))
    train_df["id"] = train_df["id"].astype(str)
    train_df["label_int"] = train_df["label"].map(LABEL_MAP).astype(int)

    rows: List[Dict[str, float | int | str]] = []
    for sid, label_int in zip(train_df["id"].tolist(), train_df["label_int"].tolist()):
        video_path = os.path.join(data_root, "train", sid, "simulation.mp4")
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        ok, first = cap.read()
        if not ok:
            cap.release()
            continue

        first_gray = cv2.cvtColor(cv2.resize(first, cfg.resize), cv2.COLOR_BGR2GRAY).astype(np.float32)
        prev_gray = first_gray
        mad_to_first: List[float] = []
        mad_prev: List[float] = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(cv2.resize(frame, cfg.resize), cv2.COLOR_BGR2GRAY).astype(np.float32)
            mad_to_first.append(float(np.mean(np.abs(gray - first_gray))))
            mad_prev.append(float(np.mean(np.abs(gray - prev_gray))))
            prev_gray = gray
        cap.release()

        if len(mad_to_first) == 0:
            max_diff_first = 0.0
            mean_diff_prev = 0.0
            first_move_thr2 = -1
            first_move_thr5 = -1
            first_move_thr10 = -1
        else:
            arr_first = np.array(mad_to_first, dtype=np.float32)
            arr_prev = np.array(mad_prev, dtype=np.float32)
            max_diff_first = float(arr_first.max())
            mean_diff_prev = float(arr_prev.mean())
            first_move_thr2 = _first_hit(arr_first, cfg.thr_low)
            first_move_thr5 = _first_hit(arr_first, cfg.thr_mid)
            first_move_thr10 = _first_hit(arr_first, cfg.thr_high)

        rows.append(
            {
                "id": sid,
                "label_int": int(label_int),
                "frames": total,
                "fps": fps,
                "max_diff_first": max_diff_first,
                "mean_diff_prev": mean_diff_prev,
                "first_move_thr2": first_move_thr2,
                "first_move_thr5": first_move_thr5,
                "first_move_thr10": first_move_thr10,
                "severity_bucket": _severity_bucket(max_diff_first),
                "onset_bucket": _onset_bucket(first_move_thr2, first_move_thr5),
                "soft_target": _soft_target_from_motion(int(label_int), max_diff_first, mean_diff_prev),
            }
        )

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


def infer_feature_dim_from_dir(feature_dir: Optional[str]) -> int:
    if not feature_dir or not os.path.isdir(feature_dir):
        return 0
    for name in sorted(os.listdir(feature_dir)):
        if not name.endswith(".npy"):
            continue
        path = os.path.join(feature_dir, name)
        arr = np.load(path)
        arr = np.asarray(arr, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            return int(arr.size)
    return 0


def _read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_records(data_dir: str, split: str, csv_name: Optional[str]) -> List[Record]:
    split_dir = os.path.join(data_dir, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Missing split dir: {split_dir}")

    records: List[Record] = []
    if csv_name is None:
        ids = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
        for sid in ids:
            base = os.path.join(split_dir, sid)
            records.append(
                Record(
                    sample_id=str(sid),
                    front_path=os.path.join(base, "front.png"),
                    top_path=os.path.join(base, "top.png"),
                    video_path=None,
                    label=None,
                    source_split=split,
                )
            )
        return records

    df = pd.read_csv(os.path.join(data_dir, csv_name))
    df["id"] = df["id"].astype(str)
    df["label_int"] = df["label"].map(LABEL_MAP)
    if df["label_int"].isna().any():
        bad = df[df["label_int"].isna()]["label"].unique().tolist()
        raise ValueError(f"Unknown labels in {csv_name}: {bad}")

    for sid, y in zip(df["id"].tolist(), df["label_int"].tolist()):
        base = os.path.join(split_dir, sid)
        vpath = os.path.join(base, "simulation.mp4") if split == "train" else None
        records.append(
            Record(
                sample_id=str(sid),
                front_path=os.path.join(base, "front.png"),
                top_path=os.path.join(base, "top.png"),
                video_path=vpath if (vpath and os.path.isfile(vpath)) else None,
                label=int(y),
                source_split=split,
            )
        )
    return records


def load_labeled_records(data_dir: str, splits: Sequence[str] = ("train", "dev")) -> List[Record]:
    csv_map = {"train": "train.csv", "dev": "dev.csv"}
    records: List[Record] = []
    for split in splits:
        csv_name = csv_map.get(split)
        if csv_name is None:
            raise ValueError(f"Unsupported labeled split: {split}")
        records.extend(load_records(data_dir, split, csv_name))
    return records


def load_motion_targets_map(motion_targets_csv: Optional[str]) -> Dict[str, Dict[str, float]]:
    motion_targets: Dict[str, Dict[str, float]] = {}
    if motion_targets_csv is None or not os.path.isfile(motion_targets_csv):
        return motion_targets

    mdf = pd.read_csv(motion_targets_csv)
    mdf["id"] = mdf["id"].astype(str)
    for _, row in mdf.iterrows():
        motion_targets[str(row["id"])] = {
            "soft_target": float(row.get("soft_target", np.nan)),
            "max_diff_first": float(row.get("max_diff_first", np.nan)),
            "mean_diff_prev": float(row.get("mean_diff_prev", np.nan)),
            "onset_bucket": int(row.get("onset_bucket", -1)),
            "severity_bucket": int(row.get("severity_bucket", -1)),
        }
    return motion_targets


def build_source_label_folds(records: Sequence[Record], n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")

    stratify_keys = []
    for record in records:
        if record.label is None:
            raise ValueError("All records used for CV must be labeled.")
        stratify_keys.append(f"{record.source_split}_{record.label}")

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    indices = np.arange(len(records))
    return list(splitter.split(indices, stratify_keys))


class StabilityDataset(Dataset):
    def __init__(
        self,
        records: List[Record],
        transform: A.BasicTransform,
        video_frames: int = 8,
        use_video: bool = False,
        motion_targets: Optional[Dict[str, Dict[str, float]]] = None,
        checkerboard_top_normalize: bool = False,
        vjepa_feature_dir: Optional[str] = None,
        vjepa_feature_dim: int = 0,
    ):
        self.records = records
        self.transform = transform
        self.video_frames = int(video_frames)
        self.use_video = bool(use_video)
        self.motion_targets = motion_targets or {}
        self.top_normalizer = None
        if checkerboard_top_normalize and CheckerboardTopNormalizer is not None and CheckerboardTopNormConfig is not None:
            self.top_normalizer = CheckerboardTopNormalizer(CheckerboardTopNormConfig(enabled=True))
        self.vjepa_feature_dir = vjepa_feature_dir or None
        self.vjepa_feature_dim = int(vjepa_feature_dim)
        if self.vjepa_feature_dim <= 0:
            self.vjepa_feature_dim = infer_feature_dim_from_dir(self.vjepa_feature_dir)

    def __len__(self) -> int:
        return len(self.records)

    def _load_vjepa_feature(self, sample_id: str, source_split: str) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.vjepa_feature_dim <= 0:
            return torch.empty(0, dtype=torch.float32), torch.tensor(False, dtype=torch.bool)
        if source_split != "train" or not self.vjepa_feature_dir:
            return torch.full((self.vjepa_feature_dim,), float("nan"), dtype=torch.float32), torch.tensor(False, dtype=torch.bool)
        path = os.path.join(self.vjepa_feature_dir, f"{sample_id}.npy")
        if not os.path.isfile(path):
            return torch.full((self.vjepa_feature_dim,), float("nan"), dtype=torch.float32), torch.tensor(False, dtype=torch.bool)
        feat = np.load(path)
        feat = np.asarray(feat, dtype=np.float32).reshape(-1)
        if feat.size != self.vjepa_feature_dim:
            raise ValueError(
                f"Unexpected V-JEPA feature dim for {path}: got {feat.size}, expected {self.vjepa_feature_dim}"
            )
        return torch.from_numpy(feat), torch.tensor(True, dtype=torch.bool)

    def _apply_transform_replay(
        self, front: np.ndarray, top: np.ndarray, video_frames: Optional[List[np.ndarray]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert isinstance(self.transform, A.ReplayCompose)
        out = self.transform(image=front)
        replay = out["replay"]
        front_t: torch.Tensor = out["image"]
        top_t: torch.Tensor = A.ReplayCompose.replay(replay, image=top)["image"]

        if not self.use_video:
            video_t = torch.zeros((self.video_frames, *front_t.shape), dtype=front_t.dtype)
            return front_t, top_t, video_t

        if video_frames is None or len(video_frames) == 0:
            video_t = torch.zeros((self.video_frames, *front_t.shape), dtype=front_t.dtype)
            return front_t, top_t, video_t

        vf = [A.ReplayCompose.replay(replay, image=frame)["image"] for frame in video_frames]
        video_t = torch.stack(vf, dim=0)
        return front_t, top_t, video_t

    def _apply_transform(
        self, front: np.ndarray, top: np.ndarray, video_frames: Optional[List[np.ndarray]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        front_t: torch.Tensor = self.transform(image=front)["image"]
        top_t: torch.Tensor = self.transform(image=top)["image"]

        if not self.use_video:
            video_t = torch.zeros((self.video_frames, *front_t.shape), dtype=front_t.dtype)
            return front_t, top_t, video_t

        if video_frames is None or len(video_frames) == 0:
            video_t = torch.zeros((self.video_frames, *front_t.shape), dtype=front_t.dtype)
            return front_t, top_t, video_t

        vf = [self.transform(image=frame)["image"] for frame in video_frames]
        video_t = torch.stack(vf, dim=0)
        return front_t, top_t, video_t

    def __getitem__(self, idx: int):
        record = self.records[idx]
        front = _read_rgb(record.front_path)
        top = _read_rgb(record.top_path)
        if self.top_normalizer is not None:
            top = np.asarray(self.top_normalizer.normalize(record.top_path, Image.fromarray(top)))

        has_video = False
        video_frames: Optional[List[np.ndarray]] = None
        if self.use_video and record.video_path is not None and os.path.isfile(record.video_path):
            video_frames = read_video_uniform_frames(record.video_path, self.video_frames)
            has_video = len(video_frames) == self.video_frames
            if not has_video:
                video_frames = None

        if isinstance(self.transform, A.ReplayCompose):
            front_t, top_t, video_t = self._apply_transform_replay(front, top, video_frames)
        else:
            front_t, top_t, video_t = self._apply_transform(front, top, video_frames)

        vjepa_feature, has_vjepa_feature = self._load_vjepa_feature(record.sample_id, record.source_split)
        y = -1 if record.label is None else int(record.label)
        motion = self.motion_targets.get(record.sample_id, {})
        return {
            "front": front_t,
            "top": top_t,
            "video": video_t,
            "has_video": torch.tensor(has_video, dtype=torch.bool),
            "label": torch.tensor(y, dtype=torch.long),
            "soft_target": torch.tensor(float(motion.get("soft_target", float("nan"))), dtype=torch.float32),
            "max_diff_first": torch.tensor(float(motion.get("max_diff_first", float("nan"))), dtype=torch.float32),
            "mean_diff_prev": torch.tensor(float(motion.get("mean_diff_prev", float("nan"))), dtype=torch.float32),
            "onset_bucket": torch.tensor(int(motion.get("onset_bucket", -1)), dtype=torch.long),
            "severity_bucket": torch.tensor(int(motion.get("severity_bucket", -1)), dtype=torch.long),
            "vjepa_feature": vjepa_feature,
            "has_vjepa_feature": has_vjepa_feature,
            "sample_id": record.sample_id,
            "source_split": record.source_split,
        }


class TeacherDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        img_size: int = 384,
        video_frames: int = 8,
        batch_size: int = 8,
        num_workers: int = 4,
        val_ratio: float = 0.15,
        seed: int = 42,
        use_preset: bool = False,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.img_size = img_size
        self.video_frames = video_frames
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.seed = seed
        self.use_preset = bool(use_preset)
        self.train_ds: Optional[Dataset] = None
        self.val_ds: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None):
        records = load_records(self.data_dir, "train", "train.csv")
        y = np.array([r.label for r in records], dtype=int)
        tr_idx, va_idx = train_test_split(
            np.arange(len(records)),
            test_size=self.val_ratio,
            random_state=self.seed,
            shuffle=True,
            stratify=y,
        )
        tr = [records[i] for i in tr_idx]
        va = [records[i] for i in va_idx]
        tfm_train = build_train_replay_transform(self.img_size, use_preset=self.use_preset)
        tfm_eval = build_eval_transform(self.img_size, use_preset=self.use_preset)
        self.train_ds = StabilityDataset(tr, tfm_train, video_frames=self.video_frames, use_video=True)
        self.val_ds = StabilityDataset(va, tfm_eval, video_frames=self.video_frames, use_video=True)

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=True, drop_last=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)


class StudentDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        img_size: int = 384,
        video_frames: int = 8,
        batch_size: int = 16,
        num_workers: int = 4,
        use_video: bool = False,
        motion_targets_csv: Optional[str] = None,
        use_preset: bool = False,
        vjepa_feature_dir: Optional[str] = None,
        vjepa_feature_dim: int = 0,
        include_dev_in_train: bool = False,
        dev_train_fraction: float = 0.5,
        seed: int = 42,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.img_size = img_size
        self.video_frames = video_frames
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_video = use_video
        self.motion_targets_csv = motion_targets_csv
        self.use_preset = bool(use_preset)
        self.vjepa_feature_dir = vjepa_feature_dir
        self.vjepa_feature_dim = int(vjepa_feature_dim)
        self.include_dev_in_train = bool(include_dev_in_train)
        self.dev_train_fraction = float(dev_train_fraction)
        self.seed = int(seed)
        self.train_ds: Optional[Dataset] = None
        self.val_ds: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None):
        train_records = load_records(self.data_dir, "train", "train.csv")
        dev_records = load_records(self.data_dir, "dev", "dev.csv")
        if self.include_dev_in_train:
            dev_labels = np.array([int(r.label) for r in dev_records], dtype=np.int64)
            dev_train_idx, dev_val_idx = train_test_split(
                np.arange(len(dev_records)),
                train_size=self.dev_train_fraction,
                random_state=self.seed,
                stratify=dev_labels,
                shuffle=True,
            )
            train_records = train_records + [dev_records[i] for i in dev_train_idx]
            dev_records = [dev_records[i] for i in dev_val_idx]

        motion_targets = load_motion_targets_map(self.motion_targets_csv)
        tfm_train = build_train_replay_transform(self.img_size, use_preset=self.use_preset)
        tfm_eval = build_eval_transform(self.img_size, use_preset=self.use_preset)
        self.train_ds = StabilityDataset(
            train_records,
            tfm_train,
            video_frames=self.video_frames,
            use_video=self.use_video,
            motion_targets=motion_targets,
            checkerboard_top_normalize=self.use_preset,
            vjepa_feature_dir=self.vjepa_feature_dir,
            vjepa_feature_dim=self.vjepa_feature_dim,
        )
        self.val_ds = StabilityDataset(
            dev_records,
            tfm_eval,
            video_frames=self.video_frames,
            use_video=self.use_video,
            motion_targets=None,
            checkerboard_top_normalize=self.use_preset,
            vjepa_feature_dir=self.vjepa_feature_dir,
            vjepa_feature_dim=self.vjepa_feature_dim,
        )

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=True, drop_last=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)


class StudentFoldDataModule(pl.LightningDataModule):
    def __init__(
        self,
        train_records: Sequence[Record],
        val_records: Sequence[Record],
        img_size: int = 384,
        video_frames: int = 8,
        batch_size: int = 16,
        num_workers: int = 4,
        use_video: bool = False,
        motion_targets_csv: Optional[str] = None,
        use_preset: bool = False,
        vjepa_feature_dir: Optional[str] = None,
        vjepa_feature_dim: int = 0,
        include_dev_in_train: bool = False,
        dev_train_fraction: float = 0.5,
        seed: int = 42,
    ):
        super().__init__()
        self.train_records = list(train_records)
        self.val_records = list(val_records)
        self.img_size = img_size
        self.video_frames = video_frames
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_video = bool(use_video)
        self.motion_targets_csv = motion_targets_csv
        self.use_preset = bool(use_preset)
        self.vjepa_feature_dir = vjepa_feature_dir
        self.vjepa_feature_dim = int(vjepa_feature_dim)
        self.include_dev_in_train = bool(include_dev_in_train)
        self.dev_train_fraction = float(dev_train_fraction)
        self.seed = int(seed)
        self.train_ds: Optional[Dataset] = None
        self.val_ds: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None):
        motion_targets = load_motion_targets_map(self.motion_targets_csv)
        tfm_train = build_train_replay_transform(self.img_size, use_preset=self.use_preset)
        tfm_eval = build_eval_transform(self.img_size, use_preset=self.use_preset)
        self.train_ds = StabilityDataset(
            self.train_records,
            tfm_train,
            video_frames=self.video_frames,
            use_video=self.use_video,
            motion_targets=motion_targets,
            checkerboard_top_normalize=self.use_preset,
            vjepa_feature_dir=self.vjepa_feature_dir,
            vjepa_feature_dim=self.vjepa_feature_dim,
        )
        self.val_ds = StabilityDataset(
            self.val_records,
            tfm_eval,
            video_frames=self.video_frames,
            use_video=self.use_video,
            motion_targets=motion_targets,
            checkerboard_top_normalize=self.use_preset,
            vjepa_feature_dir=self.vjepa_feature_dir,
            vjepa_feature_dim=self.vjepa_feature_dim,
        )

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=True, drop_last=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)


def build_test_loader(
    data_dir: str,
    img_size: int,
    batch_size: int,
    num_workers: int = 4,
    use_preset: bool = False,
) -> Tuple[DataLoader, List[str]]:
    records = load_records(data_dir, "test", None)
    tfm = build_eval_transform(img_size, use_preset=use_preset)
    ds = StabilityDataset(records, tfm, video_frames=1, use_video=False, checkerboard_top_normalize=use_preset)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    ids = [r.sample_id for r in records]
    return dl, ids
