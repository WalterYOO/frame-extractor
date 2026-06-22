"""Video information utilities."""

import logging
from pathlib import Path

import cv2

from frame_extractor.models import VideoInfo

logger = logging.getLogger(__name__)


def get_video_info(video_path: str | Path) -> VideoInfo:
    """Read video metadata via OpenCV."""

    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0.0

    cap.release()

    return VideoInfo(
        path=path,
        resolution=(width, height),
        fps=fps,
        duration_sec=duration_sec,
        total_frames=total_frames,
    )
