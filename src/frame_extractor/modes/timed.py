"""Timed extraction mode — extract frames at fixed intervals via ffmpeg."""

import logging
import subprocess
from collections.abc import Iterable
from pathlib import Path

import cv2

from frame_extractor.models import ExtractedFrame
from frame_extractor.modes.base import ExtractionMode
from frame_extractor.quality.brisque import score_frame

logger = logging.getLogger(__name__)


class TimedMode(ExtractionMode):
    """Extract frames at fixed time or frame intervals."""

    def __init__(
        self,
        interval_sec: float | None = None,
        interval_frames: int | None = None,
        output_dir: str | Path = ".",
        fmt: str = "png",
    ):
        if interval_sec is None and interval_frames is None:
            raise ValueError("interval_sec or interval_frames required")
        self._interval_sec = interval_sec
        self._interval_frames = interval_frames
        self._output_dir = Path(output_dir)
        self._fmt = fmt
        self._fps: float | None = None
        self._total_frames: int | None = None

    def extract(self, video_path: str) -> Iterable[ExtractedFrame]:
        video = cv2.VideoCapture(video_path)
        if not video.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        self._fps = video.get(cv2.CAP_PROP_FPS)
        self._total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        if self._fps <= 0:
            raise ValueError("Cannot determine FPS")

        # Compute target frame indices
        step = self._interval_frames or int((self._interval_sec or 2.0) * self._fps)

        target_indices = list(range(0, self._total_frames, step))
        logger.info(
            "Timed mode: %d target frames at step %d (%.1ffps, %d total frames)",
            len(target_indices),
            step,
            self._fps,
            self._total_frames,
        )

        self._output_dir.mkdir(parents=True, exist_ok=True)

        # Use ffmpeg to extract all target frames at once
        timestamps = [i / self._fps for i in target_indices]
        tmp_dir = self._output_dir / "tmp_timed"
        tmp_dir.mkdir(exist_ok=True)

        select_expr = "+".join(f"eq(t,{t:.4f})" for t in timestamps)
        tmp_pattern = str(tmp_dir / f"frame_%05d.{self._fmt}")

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vf",
            f"select='{select_expr}'",
            "-vsync",
            "vfr",
            tmp_pattern,
        ]
        logger.info("Running ffmpeg for timed extraction")
        subprocess.run(cmd, check=True, capture_output=True, text=True)

        # Read extracted tmp frames and score with BRISQUE
        tmp_files = sorted(tmp_dir.glob(f"*.{self._fmt}"))

        for idx, tmp_file in enumerate(tmp_files):
            frame_idx = target_indices[idx]
            out_name = f"frame_{idx + 1:05d}.{self._fmt}"
            out_path = self._output_dir / out_name
            tmp_file.rename(out_path)

            _, brisque_score = score_frame(frame_idx, video)
            timestamp = frame_idx / self._fps

            ef = ExtractedFrame(
                path=out_path,
                timestamp_sec=round(timestamp, 3),
                brisque_score=round(brisque_score, 2),
                overlap_with_prev=None,
                offset_from_candidate=0,
                original_frame_idx=frame_idx,
            )
            logger.info(
                "Frame %d/%d: idx %d, BRISQUE=%.2f",
                idx + 1,
                len(target_indices),
                frame_idx,
                brisque_score,
            )
            yield ef

        video.release()
