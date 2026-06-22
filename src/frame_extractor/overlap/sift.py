"""SIFT-based overlap calculation with homography IoU."""

import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_MAX_WIDTH = 960  # downscale threshold for performance

_sift: cv2.SIFT | None = None
_flann: cv2.FlannBasedMatcher | None = None


def _get_sift() -> cv2.SIFT:
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create()
        if _sift is None:
            raise RuntimeError(
                "SIFT not available in this OpenCV build. "
                "Install opencv-contrib-python or use ORB fallback."
            )
    return _sift


def _get_flann() -> cv2.FlannBasedMatcher:
    global _flann
    if _flann is None:
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        _flann = cv2.FlannBasedMatcher(index_params, search_params)
    return _flann


def _resize_for_sift(img: np.ndarray) -> np.ndarray:
    """Downscale image to MAX_WIDTH while preserving aspect ratio."""
    h, w = img.shape[:2]
    if w <= _MAX_WIDTH:
        return img
    scale = _MAX_WIDTH / w
    return cv2.resize(img, (int(w * scale), int(h * scale)))


def _extract_features(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract SIFT keypoints and descriptors."""
    resized = _resize_for_sift(img)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else resized
    sift = _get_sift()
    kp, desc = sift.detectAndCompute(gray, None)
    if desc is None:
        return np.empty((0, 1)), np.empty((0,))
    return kp, desc


def _polygon_area(poly: np.ndarray) -> float:
    """Compute polygon area using shoelace formula."""
    x = poly[:, 0]
    y = poly[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2.0)


def _clip_polygon_by_line(poly: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Clip polygon against line ax + by + c = 0 (keep where ax+by+c >= 0)."""
    if len(poly) == 0:
        return poly
    result = []
    n = len(poly)
    for i in range(n):
        curr = poly[i]
        prev = poly[(i - 1) % n]
        curr_val = a * curr[0] + b * curr[1] + c
        prev_val = a * prev[0] + b * prev[1] + c
        if curr_val >= 0:
            if prev_val < 0:
                t = abs(prev_val) / (abs(prev_val) + abs(curr_val))
                result.append(prev + t * (curr - prev))
            result.append(curr)
        elif prev_val >= 0:
            t = abs(prev_val) / (abs(prev_val) + abs(curr_val))
            result.append(prev + t * (curr - prev))
    return np.array(result) if len(result) > 0 else np.empty((0, 2))


def _polygon_intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute intersection of two convex polygons via Sutherland-Hodgman."""
    if len(a) < 3 or len(b) < 3:
        return np.empty((0, 2))
    clipped = a
    n = len(b)
    for i in range(n):
        p1 = b[i]
        p2 = b[(i + 1) % n]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        # Normal pointing inward
        a_coef = -dy
        b_coef = dx
        c_coef = dy * p1[0] - dx * p1[1]
        clipped = _clip_polygon_by_line(clipped, a_coef, b_coef, c_coef)
        if len(clipped) < 3:
            break
    return clipped


def _polygon_iou(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Compute IoU between two convex polygons."""
    intersection = _polygon_intersection(poly_a, poly_b)
    if len(intersection) < 3:
        return 0.0
    inter_area = _polygon_area(intersection)
    union_area = _polygon_area(poly_a) + _polygon_area(poly_b) - inter_area
    if union_area == 0:
        return 0.0
    return inter_area / union_area


def _get_resized_corners(img_shape: tuple, max_width: int = _MAX_WIDTH) -> np.ndarray:
    """Get image corners after the same resize applied by _resize_for_sift."""
    h, w = img_shape[:2]
    if w <= max_width:
        return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    scale = max_width / w
    return np.array(
        [
            [0, 0],
            [w * scale, 0],
            [w * scale, h * scale],
            [0, h * scale],
        ],
        dtype=np.float32,
    )


def compute_iou_from_images(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute overlap IoU between two frames using SIFT + homography."""
    kp_a, desc_a = _extract_features(img_a)
    kp_b, desc_b = _extract_features(img_b)

    if len(kp_a) < 4 or len(kp_b) < 4:
        logger.warning("Not enough SIFT features for IoU calculation")
        return 0.0

    flann = _get_flann()
    matches = flann.knnMatch(desc_a, desc_b, k=2)

    # Ratio test (Lowe's test)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 4:
        logger.warning("Too few good matches for homography")
        return 0.0

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])

    H, _mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC)
    if H is None:
        logger.warning("Homography estimation failed")
        return 0.0

    corners_a = _get_resized_corners(img_a.shape)
    corners_b = _get_resized_corners(img_b.shape)

    corners_a_col = corners_a.reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners_a_col, H).reshape(-1, 2)

    return _polygon_iou(warped, corners_b)


class SIFTOverlapCalculator:
    """Compute IoU between frames read from a video, with descriptor caching."""

    def __init__(self, video_reader: cv2.VideoCapture):
        self._cap = video_reader
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _get_features(self, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
        if frame_idx in self._cache:
            cached = self._cache[frame_idx]
            if cached is not None:
                return cached

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self._cap.read()
        if not ret:
            self._cache[frame_idx] = (np.empty((0, 1)), np.empty((0,)))
            return (np.empty((0, 1)), np.empty((0,)))

        kp, desc = _extract_features(frame)
        self._cache[frame_idx] = (kp, desc)
        return (kp, desc)

    def compute_iou(self, frame_a: int, frame_b: int) -> float:
        """Compute IoU between two frames by their indices."""
        t0 = time.time()
        kp_a, desc_a = self._get_features(frame_a)
        kp_b, desc_b = self._get_features(frame_b)

        if len(kp_a) < 4 or len(kp_b) < 4:
            logger.debug(
                "  SIFT frame %d<->%d: not enough features (%d, %d)",
                frame_a,
                frame_b,
                len(kp_a),
                len(kp_b),
            )
            return 0.0

        flann = _get_flann()
        matches = flann.knnMatch(desc_a, desc_b, k=2)

        good = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append(m)

        if len(good) < 4:
            logger.debug(
                "  SIFT frame %d<->%d: too few matches (%d)",
                frame_a,
                frame_b,
                len(good),
            )
            return 0.0

        pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
        pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])

        H, _mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC)
        if H is None:
            logger.debug(
                "  SIFT frame %d<->%d: homography failed (%.2fs)",
                frame_a,
                frame_b,
                time.time() - t0,
            )
            return 0.0

        # Get original frame shapes for corner calculation
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_a)
        ret_a, f_a = self._cap.read()
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_b)
        ret_b, f_b = self._cap.read()

        if not ret_a or not ret_b:
            return 0.0

        corners_a = _get_resized_corners(f_a.shape)
        corners_b = _get_resized_corners(f_b.shape)

        corners_a_col = corners_a.reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(corners_a_col, H).reshape(-1, 2)

        result = _polygon_iou(warped, corners_b)
        elapsed = time.time() - t0
        logger.debug(
            "  SIFT frame %d<->%d: %d features, %d matches, IoU=%.4f (%.2fs)",
            frame_a,
            frame_b,
            len(kp_a),
            len(good),
            result,
            elapsed,
        )
        return result
