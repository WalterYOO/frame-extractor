"""Overlap calculation utilities."""

from frame_extractor.overlap.base import OverlapCalculator
from frame_extractor.overlap.raft import RAFTOverlapCalculator
from frame_extractor.overlap.sift import SIFTOverlapCalculator

__all__ = ["OverlapCalculator", "RAFTOverlapCalculator", "SIFTOverlapCalculator"]
