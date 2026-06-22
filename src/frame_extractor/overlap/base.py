"""Base class for overlap calculation."""

from typing import Protocol


class OverlapCalculator(Protocol):
    """Interface for computing overlap between two frames."""

    def compute_iou(self, frame_a: int, frame_b: int) -> float:
        """Compute IoU between two frames identified by index."""
