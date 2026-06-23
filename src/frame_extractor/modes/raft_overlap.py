"""RAFT overlap extraction mode — coarse-fine search using match ratio."""

import logging
import time
from collections.abc import Iterable
from pathlib import Path

import cv2

from frame_extractor.models import ExtractedFrame
from frame_extractor.modes.base import ExtractionMode
from frame_extractor.overlap.raft import RAFTOverlapCalculator

logger = logging.getLogger(__name__)

_INF = float("inf")


class RaftOverlapMode(ExtractionMode):
    """Extract frames using RAFT match ratio with coarse-fine search.

    Two-level search with adaptive coarse step:
    1. Coarse search steps forward by ``coarse_step`` until overlap drops
       below the lower bound, indicating significant scene change.
    2. Fine search scans the range between the straddling coarse probes at
       ``fine_step`` resolution and picks the frame closest to the expected
       overlap.
    3. After each selection, the coarse step is updated via weighted moving
       average with the actual spacing, so it adapts to the video's motion
       speed.

    Parameters
    ----------
    coarse_step :
        Initial frame stride during coarse search (default 60).
    fine_step :
        Frame stride during fine search (default 10).
    expected_overlap :
        Target overlap ratio (default 0.80).
    overlap_upper :
        Upper bound for overlap acceptance (default 0.85).
    overlap_lower :
        Lower bound for overlap acceptance (default 0.75).
    coarse_step_mode :
        Coarse step update mode: "fixed", "wma", "momentum" (default "wma").
    coarse_step_weight :
        Weight of the old coarse step in WMA mode (default 0.9).
        New step = weight * old + (1 - weight) * actual_spacing.
        Higher values make the step adapt more slowly.
    coarse_step_momentum :
        Momentum coefficient in momentum mode (default 0.9).
        velocity = momentum * velocity + (1 - momentum) * (spacing - step)
        Higher values smooth the adaptation more.
    coarse_step_max :
        Maximum coarse step. None means unlimited (default None).
    output_dir :
        Directory to write extracted frames.
    fmt :
        Output image format (default 'jpg').
    """

    def __init__(
        self,
        coarse_step: int = 60,
        fine_step: int = 10,
        expected_overlap: float = 0.80,
        overlap_upper: float = 0.85,
        overlap_lower: float = 0.75,
        coarse_step_weight: float = 0.9,
        coarse_step_momentum: float = 0.9,
        coarse_step_mode: str = "wma",
        coarse_step_max: int | None = None,
        max_frames: int | None = None,
        output_dir: str | Path = ".",
        fmt: str = "jpg",
    ):
        if coarse_step < 1:
            raise ValueError("coarse_step must be >= 1")
        if fine_step < 1 or fine_step >= coarse_step:
            raise ValueError("fine_step must be >= 1 and < coarse_step")
        if not (overlap_lower <= expected_overlap <= overlap_upper):
            raise ValueError(
                "expected_overlap must be within [overlap_lower, overlap_upper]"
            )
        if not 0 < coarse_step_weight <= 1:
            raise ValueError("coarse_step_weight must be in (0, 1]")
        if not 0 < coarse_step_momentum < 1:
            raise ValueError("coarse_step_momentum must be in (0, 1)")
        if coarse_step_mode not in ("fixed", "wma", "momentum"):
            raise ValueError(
                f"Unknown coarse_step_mode '{coarse_step_mode}': "
                "expected 'fixed', 'wma', or 'momentum'"
            )
        if coarse_step_max is not None and coarse_step_max < coarse_step:
            raise ValueError(
                f"coarse_step_max ({coarse_step_max}) must be >= "
                f"coarse_step ({coarse_step})"
            )

        self._coarse_step = coarse_step
        self._coarse_step_initial = coarse_step
        self._fine_step = fine_step
        self._expected_overlap = expected_overlap
        self._overlap_upper = overlap_upper
        self._overlap_lower = overlap_lower
        self._coarse_step_weight = coarse_step_weight
        self._coarse_step_momentum = coarse_step_momentum
        self._coarse_step_mode = coarse_step_mode
        self._coarse_step_max = coarse_step_max
        self._velocity = 0.0
        self._max_frames = max_frames
        self._output_dir = Path(output_dir)
        self._fmt = fmt

        self._total_scanned: int = 0

    # --- Public API -----------------------------------------------------------

    def extract(self, video_path: str) -> Iterable[ExtractedFrame]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            raise ValueError("Cannot determine FPS")

        self._output_dir.mkdir(parents=True, exist_ok=True)
        calc = RAFTOverlapCalculator(cap)

        logger.info(
            "RaftOverlapMode: expected=%.2f [%.2f, %.2f], "
            "coarseStep=%d (mode=%s, weight=%.2f, momentum=%.2f), fineStep=%d",
            self._expected_overlap,
            self._overlap_lower,
            self._overlap_upper,
            self._coarse_step,
            self._coarse_step_mode,
            self._coarse_step_weight,
            self._coarse_step_momentum,
            self._fine_step,
        )

        # --- First frame ---
        first_idx = 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_idx)
        ret, first_frame = cap.read()
        if not ret:
            raise ValueError("Cannot read first frame")

        out_path = self._output_dir / f"frame_00001.{self._fmt}"
        cv2.imwrite(str(out_path), first_frame)

        yield ExtractedFrame(
            path=out_path,
            timestamp_sec=round(first_idx / fps, 3),
            brisque_score=0.0,
            overlap_with_prev=None,
            offset_from_candidate=0,
            original_frame_idx=first_idx,
        )

        count = 1
        last_idx: int = first_idx

        while True:
            if self._max_frames and count >= self._max_frames:
                logger.info("Reached max_frames (%d), stopping", self._max_frames)
                break

            search_start = last_idx + 1
            if search_start >= total_frames:
                break

            t_search = time.time()

            # --- Coarse search ---
            result = self._coarse_search(calc, last_idx, search_start, total_frames)

            if result is None:
                logger.info(
                    "No candidate found after frame %d, ending extraction", last_idx
                )
                break

            best_idx, best_overlap = result
            elapsed = time.time() - t_search

            # Read and write the selected frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, best_idx)
            ret, frame = cap.read()
            if not ret:
                break

            count += 1
            out_name = f"frame_{count:05d}.{self._fmt}"
            out_path = self._output_dir / out_name
            cv2.imwrite(str(out_path), frame)

            # Update coarse step based on selected mode
            actual_spacing = best_idx - last_idx
            if self._coarse_step_mode == "fixed":
                pass  # keep initial value
            elif self._coarse_step_mode == "wma":
                new_step = int(
                    self._coarse_step * self._coarse_step_weight
                    + actual_spacing * (1 - self._coarse_step_weight)
                )
                self._coarse_step = max(new_step, self._fine_step)
                if self._coarse_step_max is not None:
                    self._coarse_step = min(self._coarse_step, self._coarse_step_max)
            elif self._coarse_step_mode == "momentum":
                delta = actual_spacing - self._coarse_step
                self._velocity = (
                    self._coarse_step_momentum * self._velocity
                    + (1 - self._coarse_step_momentum) * delta
                )
                clamp = self._coarse_step / 2.0
                self._velocity = max(-clamp, min(clamp, self._velocity))
                new_step = int(self._coarse_step + self._velocity)
                self._coarse_step = max(new_step, self._fine_step)
                if self._coarse_step_max is not None:
                    self._coarse_step = min(self._coarse_step, self._coarse_step_max)

            max_frames_str = str(self._max_frames) if self._max_frames else "?"
            logger.info(
                "Frame %d/%s: idx %d, overlap=%.4f, spacing=%d, coarseStep=%d (%.1fs)",
                count,
                max_frames_str,
                best_idx,
                best_overlap,
                actual_spacing,
                self._coarse_step,
                elapsed,
            )

            yield ExtractedFrame(
                path=out_path,
                timestamp_sec=round(best_idx / fps, 3),
                brisque_score=0.0,
                overlap_with_prev=round(best_overlap, 4),
                offset_from_candidate=0,
                original_frame_idx=best_idx,
            )

            last_idx = best_idx

        cap.release()

        logger.info(
            "RAFT extraction done: %d frames, %d overlap computations",
            count,
            self._total_scanned,
        )

    # --- Internal: coarse-fine search ----------------------------------------

    def _coarse_search(
        self,
        calc: RAFTOverlapCalculator,
        last_idx: int,
        search_start: int,
        total_frames: int,
    ) -> tuple[int, float] | None:
        """Run coarse search from ``search_start``.

        Returns (best_frame_idx, best_overlap) or None if no candidate found.
        """
        prev_probe: int | None = None
        probe = last_idx + self._coarse_step

        while probe < total_frames:
            probe = min(probe, total_frames - 1)
            if probe == last_idx:
                probe += self._coarse_step
                continue

            overlap = calc.compute_overlap(last_idx, probe)
            self._total_scanned += 1
            logger.debug(
                "Coarse: frame %d -> %d, overlap=%.4f",
                last_idx,
                probe,
                overlap,
            )

            if self._overlap_lower <= overlap <= self._overlap_upper:
                logger.debug(
                    "Coarse accept: frame %d (overlap=%.4f within [%.2f, %.2f])",
                    probe,
                    overlap,
                    self._overlap_lower,
                    self._overlap_upper,
                )
                return probe, overlap

            if overlap > self._overlap_upper:
                prev_probe = probe
                probe += self._coarse_step
                continue

            # overlap < overlap_lower: trigger fine search
            if prev_probe is None or prev_probe <= last_idx:
                fine_start = last_idx + self._fine_step
            else:
                fine_start = prev_probe

            fine_end = probe
            logger.debug(
                "Fine search triggered: frame %d..%d (step=%d)",
                fine_start,
                fine_end,
                self._fine_step,
            )

            return self._fine_search(calc, last_idx, fine_start, fine_end)

        return None

    def _fine_search(
        self,
        calc: RAFTOverlapCalculator,
        last_idx: int,
        fine_start: int,
        fine_end: int,
    ) -> tuple[int, float]:
        """Scan [fine_start, fine_end] at fine_step resolution.

        Returns (best_frame_idx, best_overlap) — the frame whose overlap
        is closest to ``expected_overlap``.
        """
        best_idx = fine_start
        best_overlap = 0.0
        best_err = _INF

        for f in range(fine_start, fine_end + 1, self._fine_step):
            if f == last_idx:
                continue

            f_overlap = calc.compute_overlap(last_idx, f)
            self._total_scanned += 1

            err = abs(f_overlap - self._expected_overlap)
            logger.debug(
                "  Fine: frame %d -> %d, overlap=%.4f, err=%.4f",
                last_idx,
                f,
                f_overlap,
                err,
            )

            if err < best_err:
                best_err = err
                best_idx = f
                best_overlap = f_overlap

            if f_overlap < self._overlap_lower:
                logger.debug(
                    "  Fine: overlap %.4f below lower bound %.2f at frame %d, "
                    "stopping early",
                    f_overlap,
                    self._overlap_lower,
                    f,
                )
                break

        logger.debug(
            "Fine select: frame %d (overlap=%.4f, err=%.4f)",
            best_idx,
            best_overlap,
            best_err,
        )
        return best_idx, best_overlap
