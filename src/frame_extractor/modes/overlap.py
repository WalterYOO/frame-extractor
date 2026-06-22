"""Overlap extraction mode — select frames by target IoU."""

import logging
import time
from collections import deque
from collections.abc import Iterable
from pathlib import Path

import cv2

from frame_extractor.models import ExtractedFrame
from frame_extractor.modes.base import ExtractionMode
from frame_extractor.overlap.sift import SIFTOverlapCalculator
from frame_extractor.quality.brisque import score_frame

logger = logging.getLogger(__name__)


class OverlapMode(ExtractionMode):
    """Extract frames targeting a specific IoU between consecutive frames.

    Selection priority:
    1. IoU tolerance — only frames within [target - tolerance, +inf) are candidates
    2. BRISQUE — reject candidates whose score exceeds threshold
    3. IoU closeness — pick the candidate closest to target among survivors
    """

    def __init__(
        self,
        target_iou: float = 0.65,
        iou_tolerance: float = 0.1,
        initial_seek_step: int = 30,
        sharpness_threshold: float = 40.0,
        max_frames: int | None = None,
        output_dir: str | Path = ".",
        fmt: str = "png",
    ):
        self._target_iou = target_iou
        self._iou_tolerance = iou_tolerance
        self._initial_seek_step = initial_seek_step
        self._sharpness_threshold = sharpness_threshold
        self._max_frames = max_frames
        self._output_dir = Path(output_dir)
        self._fmt = fmt
        self._total_scanned: int = 0
        self._sharpness_skipped: int = 0

    def extract(self, video_path: str) -> Iterable[ExtractedFrame]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            raise ValueError("Cannot determine FPS")

        self._output_dir.mkdir(parents=True, exist_ok=True)
        calc = SIFTOverlapCalculator(cap)

        logger.info(
            "Overlap mode: target IoU=%.2f (tol %.2f), seekStep=%d, BRISQUE<=%.1f",
            self._target_iou,
            self._iou_tolerance,
            self._initial_seek_step,
            self._sharpness_threshold,
        )

        # Extract first frame
        first_idx = 0
        _, first_score = score_frame(first_idx, cap)
        if first_score == float("inf"):
            raise ValueError("Cannot extract first frame — video may be empty")
        logger.info("First frame: idx %d, BRISQUE %.2f", first_idx, first_score)

        cap.set(cv2.CAP_PROP_POS_FRAMES, first_idx)
        ret, first_frame = cap.read()
        if not ret:
            raise ValueError("Cannot read first frame")

        out_path = self._output_dir / f"frame_00001.{self._fmt}"
        cv2.imwrite(str(out_path), first_frame)

        yield ExtractedFrame(
            path=out_path,
            timestamp_sec=round(first_idx / fps, 3),
            brisque_score=round(first_score, 2),
            overlap_with_prev=None,
            offset_from_candidate=0,
            original_frame_idx=first_idx,
        )

        last_idx: int = first_idx
        count = 1
        seek_step = self._initial_seek_step
        spacing_history: deque[int] = deque(maxlen=10)

        while True:
            if self._max_frames and count >= self._max_frames:
                logger.info("Reached max_frames (%d), stopping", self._max_frames)
                break

            # Always seek forward from last selected frame
            seek_start = last_idx + 1
            if seek_start >= total_frames:
                break

            t_step = time.time()
            coarse_ious: dict[int, float] = {}  # frame_idx -> IoU (for reuse)

            # Coarse seek: advance with constant step until IoU drops below
            # tolerance or we reach the end of video.
            probe = min(seek_start + seek_step - 1, total_frames - 1)
            while True:
                iou = calc.compute_iou(last_idx, probe)
                self._total_scanned += 1
                logger.debug(
                    "Coarse seek: frame %d -> %d, IoU=%.4f (step=%d)",
                    last_idx,
                    probe,
                    iou,
                    seek_step,
                )
                coarse_ious[probe] = iou

                if probe >= total_frames - 1:
                    break  # reached end
                if iou < self._target_iou - self._iou_tolerance:
                    break  # overshot
                probe = min(probe + seek_step, total_frames - 1)

            overshoot_frame = probe  # frame where IoU first dropped (or end)

            # Collect candidates by scanning seek_start .. overshoot_frame
            logger.info(
                "Scanning frames %d-%d for candidates...",
                seek_start,
                overshoot_frame,
            )
            candidates: list[tuple[int, float]] = []
            scan_idx = seek_start
            while scan_idx <= overshoot_frame:
                if scan_idx in coarse_ious:
                    ciou = coarse_ious[scan_idx]
                else:
                    t_scan = time.time()
                    ciou = calc.compute_iou(last_idx, scan_idx)
                    self._total_scanned += 1
                    logger.debug(
                        "  Scan frame %d: IoU=%.4f (%.2fs)",
                        scan_idx,
                        ciou,
                        time.time() - t_scan,
                    )

                if ciou < self._target_iou - self._iou_tolerance:
                    break
                candidates.append((scan_idx, ciou))
                scan_idx += 1

            scan_time = time.time() - t_step
            logger.info(
                "Found %d candidate frames [%d-%d] (%d IoU computes, %.1fs)",
                len(candidates),
                candidates[0][0] if candidates else -1,
                candidates[-1][0] if candidates else -1,
                self._total_scanned,
                scan_time,
            )

            if not candidates:
                logger.info(
                    "No candidates in tolerance window, ending extraction at frame %d",
                    last_idx,
                )
                break

            # Score all candidates with BRISQUE, filter by threshold (reject only)
            logger.info("Scanning %d candidates for BRISQUE scores...", len(candidates))
            t_brisque = time.time()
            scored: list[tuple[int, float, float]] = []
            for num, (cidx, ciou) in enumerate(candidates, 1):
                _, bscore = score_frame(cidx, cap)
                logger.debug(
                    "  Candidate frame %d: BRISQUE=%.2f %s",
                    cidx,
                    bscore,
                    "✓" if bscore <= self._sharpness_threshold else "✗ rejected",
                )
                if num % 10 == 0 or num == len(candidates):
                    logger.info(
                        "BRISQUE progress: %d/%d candidates scored (%.1fs)",
                        num,
                        len(candidates),
                        time.time() - t_brisque,
                    )
                if bscore <= self._sharpness_threshold:
                    scored.append((cidx, ciou, bscore))
            logger.info(
                "BRISQUE scoring done in %.1fs: %d/%d candidates pass (threshold %.1f)",
                time.time() - t_brisque,
                len(scored),
                len(candidates),
                self._sharpness_threshold,
            )

            if not scored:
                self._sharpness_skipped += 1
                logger.info(
                    "All %d candidates in frame range %d-%d exceed "
                    "BRISQUE threshold %.1f, ending extraction",
                    len(candidates),
                    candidates[0][0],
                    candidates[-1][0],
                    self._sharpness_threshold,
                )
                break

            # Pick candidate closest to target IoU
            scored.sort(key=lambda c: abs(c[1] - self._target_iou))
            best_idx, best_iou, brisque_score = scored[0]

            cap.set(cv2.CAP_PROP_POS_FRAMES, best_idx)
            ret, frame = cap.read()
            if not ret:
                break

            count += 1
            out_name = f"frame_{count:05d}.{self._fmt}"
            out_path = self._output_dir / out_name
            cv2.imwrite(str(out_path), frame)

            actual_spacing = best_idx - last_idx
            spacing_history.append(actual_spacing)
            seek_step = max(int(sum(spacing_history) / len(spacing_history)), 1)

            logger.info(
                "Frame %d/%d: idx %d, IoU=%.4f, BRISQUE=%.2f, spacing=%d, seekStep=%d",
                count,
                self._max_frames or "?",
                best_idx,
                best_iou,
                brisque_score,
                actual_spacing,
                seek_step,
            )
            logger.debug(
                "Seek step updated: history %s → step %d",
                list(spacing_history),
                seek_step,
            )

            ef = ExtractedFrame(
                path=out_path,
                timestamp_sec=round(best_idx / fps, 3),
                brisque_score=round(brisque_score, 2),
                overlap_with_prev=round(best_iou, 4),
                offset_from_candidate=0,
                original_frame_idx=best_idx,
            )
            yield ef

            last_idx = best_idx

        cap.release()

        logger.info(
            "Overlap extraction done: %d frames, %d IoU scans, %d BRISQUE rejections",
            count,
            self._total_scanned,
            self._sharpness_skipped,
        )
