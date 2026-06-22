"""Base class for extraction modes."""

from abc import ABC, abstractmethod
from collections.abc import Iterable

from frame_extractor.models import ExtractedFrame


class ExtractionMode(ABC):
    """Abstract base for frame extraction strategies."""

    @abstractmethod
    def extract(self, video_path: str) -> Iterable[ExtractedFrame]:
        """Extract frames and return their metadata."""
