"""RAFT optical flow-based overlap calculation using match ratio."""

import logging
import time

from typing import Any

import cv2
import numpy as np
import torch
import torchvision.models.optical_flow as optical_flow
import torchvision.transforms.functional as F  # noqa: N812

logger = logging.getLogger(__name__)

_MAX_SIZE = 640
_N_SAMPLES = 2000
_device: torch.device | None = None
_model: Any = None
_transforms: Any = None


def _get_device() -> torch.device:
    global _device
    if _device is None:
        if torch.cuda.is_available():
            _device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            _device = torch.device("mps")
        else:
            _device = torch.device("cpu")
        logger.info("RAFT device: %s", _device)
    return _device


def _load_raft():
    """Load RAFT-Large model (lazy singleton)."""
    global _model, _transforms
    if _model is None:
        t0 = time.time()
        weights = optical_flow.Raft_Large_Weights.DEFAULT
        _model = optical_flow.raft_large(weights=weights).to(_get_device())
        _model.eval()
        _transforms = weights.transforms()
        logger.info("RAFT model loaded in %.1fs on %s", time.time() - t0, _get_device())
    return _model, _transforms


def _preprocess(
    img_a: np.ndarray, img_b: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Convert BGR images to normalized RAFT input tensors.

    Resizes long side to _MAX_SIZE. Returns (tensor_a, tensor_b, new_h, new_w).
    """
    h, w = img_a.shape[:2]
    scale = _MAX_SIZE / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)

    img_a_r = cv2.resize(img_a, (new_w, new_h), interpolation=cv2.INTER_AREA)
    img_b_r = cv2.resize(img_b, (new_w, new_h), interpolation=cv2.INTER_AREA)

    img_a_rgb = cv2.cvtColor(img_a_r, cv2.COLOR_BGR2RGB)
    img_b_rgb = cv2.cvtColor(img_b_r, cv2.COLOR_BGR2RGB)

    t_a = torch.from_numpy(img_a_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    t_b = torch.from_numpy(img_b_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0

    return t_a.to(device), t_b.to(device), new_h, new_w


def _compute_match_ratio(flow: np.ndarray, h: int, w: int, n_samples: int) -> float:
    """Sample grid points and compute fraction with valid flow correspondence."""
    y_coords = np.linspace(5, h - 6, int(np.sqrt(n_samples))).astype(int)
    x_coords = np.linspace(5, w - 6, int(np.sqrt(n_samples))).astype(int)
    xx, yy = np.meshgrid(x_coords, y_coords)
    kp0 = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)

    kp0_int = kp0.astype(int)
    flow_at_kp = flow[kp0_int[:, 1], kp0_int[:, 0]]
    kp1 = kp0 + flow_at_kp

    valid = (kp1[:, 0] >= 0) & (kp1[:, 0] < w) & (kp1[:, 1] >= 0) & (kp1[:, 1] < h)
    total = len(kp0)
    return float(valid.sum()) / total if total > 0 else 0.0


class RAFTOverlapCalculator:
    """Compute inter-frame overlap using RAFT optical flow match ratio.

    Match ratio measures what fraction of uniformly-sampled points in frame A
    have valid optical flow correspondences within frame B.  This provides a
    robust overlap metric without requiring homography estimation.
    """

    def __init__(
        self,
        video_reader: cv2.VideoCapture,
        max_size: int = _MAX_SIZE,
        n_samples: int = _N_SAMPLES,
    ):
        self._cap = video_reader
        self._max_size = max_size
        self._n_samples = n_samples
        self._model, self._transforms = _load_raft()
        self._device = _get_device()

    def compute_overlap(self, frame_a: int, frame_b: int) -> float:
        """Compute overlap (match ratio) between two frame indices.

        Returns a float in [0, 1] where 1.0 means all sampled points from
        frame A have correspondences within frame B.
        """
        t0 = time.time()

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_a)
        ret_a, img_a = self._cap.read()
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_b)
        ret_b, img_b = self._cap.read()

        if not ret_a or not ret_b:
            logger.warning("Cannot read frames %d / %d", frame_a, frame_b)
            return 0.0

        orig_h, orig_w = img_a.shape[:2]

        t_a, t_b, new_h, new_w = _preprocess(img_a, img_b, self._device)

        t_a, t_b = self._transforms(t_a, t_b)
        with torch.no_grad():
            flows = self._model(t_a, t_b)
            flow = flows[-1]

        flow = F.resize(flow, [orig_h, orig_w], antialias=False)
        flow = flow.cpu().numpy()[0].transpose(1, 2, 0)
        flow[:, :, 0] *= orig_w / new_w
        flow[:, :, 1] *= orig_h / new_h

        match_ratio = _compute_match_ratio(flow, orig_h, orig_w, self._n_samples)

        elapsed = time.time() - t0
        logger.debug(
            "RAFT frame %d<->%d: match_ratio=%.4f (%.2fs)",
            frame_a,
            frame_b,
            match_ratio,
            elapsed,
        )

        return match_ratio
