"""Overlap calculation utilities."""

from frame_extractor.overlap.base import OverlapCalculator
from frame_extractor.overlap.sift import SIFTOverlapCalculator

__all__ = ["OverlapCalculator", "SIFTOverlapCalculator"]
