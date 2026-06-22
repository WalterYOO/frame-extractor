"""Tests for SIFT overlap calculation."""

import numpy as np

from frame_extractor.overlap.sift import compute_iou_from_images


def test_iou_identical_images():
    """Identical images should have IoU near 1.0."""
    img = np.random.randint(50, 200, (720, 1280, 3), dtype=np.uint8)
    import cv2

    cv2.GaussianBlur(img, (5, 5), 0)
    iou = compute_iou_from_images(img, img)
    assert iou > 0.5, f"Identical images should have high IoU, got {iou}"


def test_iou_different_images():
    """Very different images should have low IoU."""
    img_a = np.random.randint(0, 100, (720, 1280, 3), dtype=np.uint8)
    img_b = np.random.randint(150, 255, (720, 1280, 3), dtype=np.uint8)
    iou = compute_iou_from_images(img_a, img_b)
    assert iou < 0.5, f"Different images should have low IoU, got {iou}"


def test_iou_range():
    """IoU should be between 0 and 1."""
    img = np.random.randint(50, 200, (480, 640, 3), dtype=np.uint8)
    iou = compute_iou_from_images(img, img)
    assert 0.0 <= iou <= 1.0
