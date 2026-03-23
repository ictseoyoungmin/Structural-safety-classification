from __future__ import annotations

from typing import List

import cv2
import numpy as np


def read_video_uniform_frames(video_path: str, num_frames: int) -> List[np.ndarray]:
    """Read `num_frames` frames uniformly from a video.

    Returns a list of RGB uint8 images (H,W,3). If the video cannot be read,
    returns an empty list.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        return []

    idxs = np.linspace(0, frame_count - 1, num_frames).astype(int)
    frames: List[np.ndarray] = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return frames
