import os
import random
from typing import Dict

import numpy as np
import torch


LABEL_MAP: Dict[str, int] = {"stable": 1, "unstable": 0}
INV_LABEL_MAP: Dict[int, str] = {1: "stable", 0: "unstable"}


def seed_everything(seed: int = 42) -> None:
    """Best-effort reproducibility (note: some ops remain non-deterministic)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def as_device(accelerator: str) -> str:
    """Return a torch device string from a lightning-style accelerator argument."""
    if accelerator in ("gpu", "cuda") and torch.cuda.is_available():
        return "cuda"
    if accelerator == "mps" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
