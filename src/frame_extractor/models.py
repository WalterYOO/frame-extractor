"""Data models for frame extraction results."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExtractedFrame:
    """Result of extracting a single frame."""

    path: Path
    timestamp_sec: float
    brisque_score: float
    overlap_with_prev: float | None
    offset_from_candidate: int
    original_frame_idx: int


@dataclass
class VideoInfo:
    """Metadata about the input video."""

    path: Path
    resolution: tuple[int, int]
    fps: float
    duration_sec: float
    total_frames: int


@dataclass
class ExtractReport:
    """Summary statistics after extraction."""

    input_path: str
    resolution: str
    duration_sec: float
    total_frames_scanned: int
    total_frames_extracted: int
    mode: str
    sharpness_skipped: int
    average_brisque: float
    overlap_method: str
    processing_time_sec: float
