"""BRISQUE-based image quality assessment using OpenCV quality module.

Score ranges (BRISQUE scale):
    < 20: clear (almost no motion blur)
    20-40: slight motion blur
    > 40: severe motion blur (drag shadow)
"""

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Lazy-loaded OpenCV BRISQUE evaluator
_predictor: cv2.quality.QualityBRISQUE | None = None


def _get_predictor() -> cv2.quality.QualityBRISQUE:
    global _predictor
    if _predictor is None:
        _dir = Path(__file__).parent
        model_path = _dir / "brisque_model_live.yml"
        range_path = _dir / "brisque_range_live.yml"
        _predictor = cv2.quality.QualityBRISQUE_create(str(model_path), str(range_path))
    return _predictor


def compute_brisque_score(img: np.ndarray) -> float:
    """Compute BRISQUE score. Lower is better (sharper)."""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(_get_predictor().compute(img)[0])


def score_frame(
    frame_idx: int,
    video_reader: cv2.VideoCapture,
) -> tuple[int, float]:
    """Read frame at frame_idx and return (frame_idx, brisque_score).

    Frame selection is determined by IoU/interval, not sharpness.
    BRISQUE score is recorded for metadata only.
    """
    total_frames = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_idx < 0 or frame_idx >= total_frames:
        return (frame_idx, float("inf"))

    video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = video_reader.read()
    if not ret:
        return (frame_idx, float("inf"))

    return (frame_idx, compute_brisque_score(frame))
