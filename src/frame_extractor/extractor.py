"""Main frame extraction orchestrator."""

import json
import logging
import time
from pathlib import Path

from frame_extractor.modes.overlap import OverlapMode
from frame_extractor.modes.raft_overlap import RaftOverlapMode
from frame_extractor.modes.timed import TimedMode
from frame_extractor.video import get_video_info

logger = logging.getLogger(__name__)


class FrameExtractor:
    """Orchestrates frame extraction with metadata and report output."""

    def __init__(
        self,
        mode: str = "overlap",
        target_iou: float = 0.65,
        iou_tolerance: float = 0.1,
        sharpness_threshold: float = 40.0,
        interval_sec: float | None = None,
        interval_frames: int | None = None,
        initial_seek_step: int = 30,
        max_frames: int | None = None,
        # RAFT parameters
        coarse_step: int = 60,
        fine_step: int = 10,
        expected_overlap: float = 0.80,
        overlap_upper: float = 0.85,
        overlap_lower: float = 0.75,
        coarse_step_weight: float = 0.9,
        coarse_step_momentum: float = 0.9,
        coarse_step_mode: str = "wma",
        coarse_step_max: int | None = None,
    ):
        self._mode_name = mode
        self._target_iou = target_iou
        self._iou_tolerance = iou_tolerance
        self._sharpness_threshold = sharpness_threshold
        self._interval_sec = interval_sec
        self._interval_frames = interval_frames
        self._initial_seek_step = initial_seek_step
        self._max_frames = max_frames
        # RAFT params
        self._coarse_step = coarse_step
        self._fine_step = fine_step
        self._expected_overlap = expected_overlap
        self._overlap_upper = overlap_upper
        self._overlap_lower = overlap_lower
        self._coarse_step_weight = coarse_step_weight
        self._coarse_step_momentum = coarse_step_momentum
        self._coarse_step_mode = coarse_step_mode
        self._coarse_step_max = coarse_step_max

    def extract(
        self,
        input_path: str,
        output_dir: str,
        fmt: str = "jpg",
        max_frames: int | None = None,
    ) -> list:
        """Run extraction and write metadata.json + report.json."""

        vinfo = get_video_info(input_path)
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Video: %dx%d @ %.1ffps, %d frames (%.1fs)",
            vinfo.resolution[0],
            vinfo.resolution[1],
            vinfo.fps,
            vinfo.total_frames,
            vinfo.duration_sec,
        )

        # Write config.json with launch parameters
        config = {
            "input": input_path,
            "output": output_dir,
            "mode": self._mode_name,
            "format": fmt,
            "max_frames": max_frames or self._max_frames,
            "target_iou": self._target_iou,
            "iou_tolerance": self._iou_tolerance,
            "sharpness_threshold": self._sharpness_threshold,
            "initial_seek_step": self._initial_seek_step,
            "interval_sec": self._interval_sec,
            "interval_frames": self._interval_frames,
            "coarse_step": self._coarse_step,
            "fine_step": self._fine_step,
            "expected_overlap": self._expected_overlap,
            "overlap_upper": self._overlap_upper,
            "overlap_lower": self._overlap_lower,
            "coarse_step_weight": self._coarse_step_weight,
            "coarse_step_momentum": self._coarse_step_momentum,
            "coarse_step_mode": self._coarse_step_mode,
            "coarse_step_max": self._coarse_step_max,
        }
        config_path = output / "config.json"
        config_path.write_text(json.dumps(config, indent=2))
        logger.info("Wrote %s", config_path)

        if self._mode_name == "timed":
            mode = TimedMode(
                interval_sec=self._interval_sec,
                interval_frames=self._interval_frames,
                output_dir=output,
                fmt=fmt,
            )
        elif self._mode_name == "raft":
            mode = RaftOverlapMode(
                coarse_step=self._coarse_step,
                fine_step=self._fine_step,
                expected_overlap=self._expected_overlap,
                overlap_upper=self._overlap_upper,
                overlap_lower=self._overlap_lower,
                coarse_step_weight=self._coarse_step_weight,
                coarse_step_momentum=self._coarse_step_momentum,
                coarse_step_mode=self._coarse_step_mode,
                coarse_step_max=self._coarse_step_max,
                max_frames=max_frames or self._max_frames,
                output_dir=output,
                fmt=fmt,
            )
        else:
            mode = OverlapMode(
                target_iou=self._target_iou,
                iou_tolerance=self._iou_tolerance,
                sharpness_threshold=self._sharpness_threshold,
                initial_seek_step=self._initial_seek_step,
                max_frames=max_frames or self._max_frames,
                output_dir=output,
                fmt=fmt,
            )

        # Write metadata.json incrementally as frames arrives
        metadata_path = output / "metadata.json"
        metadata = []

        t0 = time.time()
        logger.info("Starting %s extraction", self._mode_name)
        frames = []
        for frame in mode.extract(input_path):
            frames.append(frame)
            metadata.append(
                {
                    "filename": frame.path.name,
                    "timestamp_sec": frame.timestamp_sec,
                    "original_frame_idx": frame.original_frame_idx,
                    "brisque_score": frame.brisque_score,
                    "offset_from_candidate": frame.offset_from_candidate,
                    "iou_with_prev": frame.overlap_with_prev,
                }
            )
            metadata_path.write_text(json.dumps(metadata, indent=2))
        elapsed = time.time() - t0
        logger.info(
            "Extraction done: %d frames in %.1fs (%.1f fps)",
            len(frames),
            elapsed,
            len(frames) / elapsed if elapsed > 0 else 0,
        )

        logger.info("Wrote %s (%d frames)", metadata_path, len(frames))

        # Write report.json
        avg_brisque = (
            sum(f.brisque_score for f in frames) / len(frames) if frames else 0.0
        )
        overlap_method = "raft" if self._mode_name == "raft" else "sift"
        report = {
            "input": input_path,
            "resolution": f"{vinfo.resolution[0]}x{vinfo.resolution[1]}",
            "duration_sec": round(vinfo.duration_sec, 2),
            "total_frames_scanned": vinfo.total_frames,
            "total_frames_extracted": len(frames),
            "mode": self._mode_name,
            "average_brisque": round(avg_brisque, 2),
            "overlap_method": overlap_method,
            "processing_time_sec": round(elapsed, 2),
        }

        report_path = output / "report.json"
        report_path.write_text(json.dumps(report, indent=2))
        logger.info("Wrote %s", report_path)

        return frames
