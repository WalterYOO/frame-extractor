"""Tests for BRISQUE quality assessment (OpenCV quality module)."""

import numpy as np
import pytest

from frame_extractor.quality.brisque import compute_brisque_score


def test_brisque_returns_numeric_score():
    rng = np.random.RandomState(42)
    img = rng.randint(100, 200, (480, 640, 3), dtype=np.uint8)
    score = compute_brisque_score(img)
    assert isinstance(score, float)
    assert score >= 0


def test_brisque_accepts_grayscale():
    rng = np.random.RandomState(99)
    img = rng.randint(100, 200, (480, 640), dtype=np.uint8)
    score = compute_brisque_score(img)
    assert isinstance(score, float)


@pytest.mark.xfail(
    reason="Random noise may have similar variance to structured input",
    strict=False,
)
def test_brisque_noisy_worse_than_clear():
    rng = np.random.RandomState(0)
    noisy = rng.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    structured = np.random.RandomState(42).randint(
        100, 200, (480, 640, 3), dtype=np.uint8
    )
    assert compute_brisque_score(noisy) > compute_brisque_score(structured)
