"""Shared helpers for LightGlue vs SIFT benchmarking."""

from pathlib import Path

import cv2
import numpy as np
import torch
from shapely.geometry import Polygon
from transformers import AutoImageProcessor, AutoModel

from frame_extractor.overlap.sift import (
    _extract_features,
    _get_flann,
    _get_resized_corners,
    _polygon_iou,
    _resize_for_sift,
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_lightglue(device: torch.device):
    """Load LightGlue + SuperPoint model, returns (processor, model)."""
    processor = AutoImageProcessor.from_pretrained("ETH-CVG/lightglue_superpoint")
    model = AutoModel.from_pretrained("ETH-CVG/lightglue_superpoint").to(device)
    model.eval()
    return processor, model


def load_color(path: str) -> np.ndarray:
    return cv2.imread(path, cv2.IMREAD_COLOR)


def _to_pil(src: str | np.ndarray) -> tuple:
    """Convert a file path or numpy array to a PIL Image. Returns (pil, w, h)."""
    from PIL import Image

    if isinstance(src, str):
        pil = Image.open(src).convert("RGB")
    else:
        pil = Image.fromarray(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))
    w, h = pil.size
    return pil, w, h


def lightglue_match(
    img_a: str | np.ndarray,
    img_b: str | np.ndarray,
    processor,
    model,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None]:
    """Run LightGlue matching, return (iou, kp0, kp1, homography).

    Accepts either file paths (str) or OpenCV frames (np.ndarray).
    """
    pil_a, w, h = _to_pil(img_a)
    pil_b, _, _ = _to_pil(img_b)

    inputs = processor([pil_a, pil_b], return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    image_sizes = [[(h, w), (h, w)]]
    results = processor.post_process_keypoint_matching(
        outputs, image_sizes, threshold=0.2
    )

    pair = results[0]
    kp0 = pair["keypoints0"].cpu().numpy()
    kp1 = pair["keypoints1"].cpu().numpy()

    pts_a = kp0.astype(np.float32)
    pts_b = kp1.astype(np.float32)

    H = None
    if len(kp0) >= 4:
        H, _ = cv2.findHomography(pts_a, pts_b, cv2.USAC_MAGSAC, 3.0)
        if H is not None:
            corners = np.array(
                [[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32
            ).reshape(-1, 1, 2)
            warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
            poly_frame = Polygon([(0, 0), (w, 0), (w, h), (0, h)])
            poly_proj = Polygon(warped)
            if not poly_proj.is_valid:
                from shapely.ops import unary_union

                poly_proj = unary_union(poly_proj.boundary).buffer(0)

            if poly_proj.is_valid and poly_frame.intersects(poly_proj):
                intersection = poly_frame.intersection(poly_proj).area
                union = poly_frame.union(poly_proj).area
                iou = intersection / union if union > 0 else 0.0
            else:
                iou = 0.0
        else:
            iou = 0.0
    else:
        iou = 0.0

    return iou, kp0, kp1, H


def essential_match(
    img_a: np.ndarray,
    img_b: np.ndarray,
    processor,
    model,
    device: torch.device,
    focal_length: float = -1,
    skip_above_homography_iou: float = 0.95,
) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """Run LightGlue matching + Essential Matrix rectification.

    Pipeline: SuperPoint keypoints → LightGlue matching →
    ``findEssentialMat`` → ``recoverPose`` → ``stereoRectify`` →
    ``initUndistortRectifyMap`` + ``remap``.

    Unlike :func:`lightglue_match` (homography-based), this method models
    the true 3D camera motion and rectifies both images so corresponding
    points share the same horizontal scanline.

    Best for: calibrated or near-calibrated cameras, non-planar scenes,
    frames with significant viewpoint change (translation-dominated).

    Parameters
    ----------
    focal_length:
        Focal length in pixels for the assumed pinhole camera matrix.
        Negative (default) means ``max(w, h)`` — roughly a 90° FOV.
        For better results, pass the actual calibrated focal length.
    skip_above_homography_iou:
        Homography IoU threshold. If two frames are nearly fully
        overlapping (IoU above this value), the essential matrix becomes
        numerically unstable due to insufficient parallax. In this case
        the function skips the essential pipeline and returns the
        homography IoU directly. Set to -1 to always run essential.

    Returns
    -------
    iou : overlap IoU estimated in the rectified space
    rect_a, rect_b : rectified images (BGR), or ``None`` on failure
    essential : 3x3 essential matrix, or ``None`` on failure
    n_inliers : number of inliers passing the cheirality test
    """
    # ruff: noqa: N806
    w, h = img_a.shape[1], img_a.shape[0]

    # Keypoint matching via LightGlue (same as lightglue_match)
    pil_a, w, h = _to_pil(img_a)
    pil_b, _, _ = _to_pil(img_b)
    inputs = processor([pil_a, pil_b], return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    image_sizes = [[(h, w), (h, w)]]
    results = processor.post_process_keypoint_matching(
        outputs, image_sizes, threshold=0.2
    )

    pair = results[0]
    kp0 = pair["keypoints0"].cpu().numpy()
    kp1 = pair["keypoints1"].cpu().numpy()

    if len(kp0) < 4:
        return 0.0, None, None, None, 0

    # --- Homography pre-check: skip if frames nearly fully overlap ---
    pts_a_h = kp0.astype(np.float32)
    pts_b_h = kp1.astype(np.float32)
    if skip_above_homography_iou >= 0 and len(kp0) >= 4:
        H_h, _ = cv2.findHomography(pts_a_h, pts_b_h, cv2.USAC_MAGSAC, 3.0)
        if H_h is not None:
            corners = np.array(
                [[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32
            ).reshape(-1, 1, 2)
            warped = cv2.perspectiveTransform(corners, H_h).reshape(-1, 2)
            poly_frame = Polygon([(0, 0), (w, 0), (w, h), (0, h)])
            poly_proj = Polygon(warped)
            if not poly_proj.is_valid:
                from shapely.ops import unary_union

                poly_proj = unary_union(poly_proj.boundary).buffer(0)

            homography_iou = 0.0
            if poly_proj.is_valid and poly_frame.intersects(poly_proj):
                intersection = poly_frame.intersection(poly_proj).area
                union = poly_frame.union(poly_proj).area
                homography_iou = intersection / union if union > 0 else 0.0

            if homography_iou >= skip_above_homography_iou:
                return homography_iou, None, None, None, 0

    # --- Essential matrix estimation ---
    if len(kp0) < 5:
        return 0.0, None, None, None, 0
    if focal_length < 0:
        focal_length = max(w, h)
    cx, cy = w / 2, h / 2
    K = np.array(
        [[focal_length, 0, cx], [0, focal_length, cy], [0, 0, 1]],
        dtype=np.float64,
    )

    pts_a = kp0.astype(np.float32)
    pts_b = kp1.astype(np.float32)

    result = cv2.findEssentialMat(
        pts_a, pts_b, K, method=cv2.RANSAC, prob=0.999, threshold=3.0
    )
    if isinstance(result, tuple):
        E, _ = result
    else:
        E = result

    if E is None or E.size == 0:
        return 0.0, None, None, None, 0

    # --- Pose recovery (cheirality test) ---
    n_inliers, R, t, _ = cv2.recoverPose(E, pts_a, pts_b, K)

    if n_inliers < 4:
        return 0.0, None, None, E, n_inliers

    # --- Stereo rectification ---
    dist = np.zeros((1, 5), dtype=np.float64)  # no distortion
    baseline = t.reshape(3, 1)
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        K,
        dist,
        K,
        dist,
        (w, h),
        R,
        baseline,
        flags=cv2.CALIB_ZERO_DISPARITY,
    )

    map1x, map1y = cv2.initUndistortRectifyMap(K, dist, R1, P1, (w, h), cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(K, dist, R2, P2, (w, h), cv2.CV_32FC1)

    rect_a = cv2.remap(img_a, map1x, map1y, cv2.INTER_LINEAR)
    rect_b = cv2.remap(img_b, map2x, map2y, cv2.INTER_LINEAR)

    # --- Overlap IoU in rectified space ---
    iou = 0.0
    shift_x = map2x[h // 2, w // 2] - map1x[h // 2, w // 2]
    n_inliers_f = int(n_inliers)
    if n_inliers_f > 0:
        x1_rect = map1x[
            kp0[:n_inliers_f, 1].astype(int), kp0[:n_inliers_f, 0].astype(int)
        ]
        x2_rect = map2x[
            kp1[:n_inliers_f, 1].astype(int), kp1[:n_inliers_f, 0].astype(int)
        ]
        disp = x2_rect - x1_rect
        pos_disp = disp[disp > 0.1]
        if len(pos_disp) > 0:
            avg_disp = np.median(pos_disp)
            depth = focal_length * abs(shift_x) / avg_disp
            a_right = -shift_x + w
            b_left = shift_x + depth / focal_length * abs(shift_x)
            overlap_width = max(0, a_right - b_left)
            span = w + abs(shift_x)
            iou = overlap_width / span if span > 0 else 0.0

    return iou, rect_a, rect_b, E, n_inliers


def sift_match(
    img_a: np.ndarray, img_b: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, list, np.ndarray | None]:
    """Run SIFT matching, return (iou, pts_a, pts_b, good_matches, homography)."""
    kp_a, desc_a = _extract_features(img_a)
    kp_b, desc_b = _extract_features(img_b)

    flann = _get_flann()
    matches = flann.knnMatch(desc_a, desc_b, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])

    H = None
    if len(good) >= 4:
        H, _ = cv2.findHomography(pts_a, pts_b, cv2.USAC_MAGSAC, 3.0)

    iou = 0.0
    if H is not None:
        corners_a = _get_resized_corners(img_a.shape)
        corners_b = _get_resized_corners(img_b.shape)
        corners_a_col = corners_a.reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(corners_a_col, H).reshape(-1, 2)
        iou = _polygon_iou(warped, corners_b)

    return iou, pts_a, pts_b, good, H


def warp_overlay(src: np.ndarray, dst: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Warp src onto an expanded canvas that fits both warped src and dst, then blend."""
    sh, sw = src.shape[:2]
    dh, dw = dst.shape[:2]

    src_corners = np.array(
        [[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32
    ).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(src_corners, H).reshape(-1, 2)

    dst_corners = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], dtype=np.float32)
    all_pts = np.concatenate([warped_corners, dst_corners], axis=0)

    x_min, y_min = all_pts.min(axis=0).astype(int)
    x_max, y_max = all_pts.max(axis=0).astype(int)

    # Cap canvas to at most 2x dst to avoid OOM when H is extreme
    max_w, max_h = dw * 2, dh * 2
    if x_max - x_min > max_w or y_max - y_min > max_h:
        center_x, center_y = dw // 2, dh // 2
        x_min = center_x - max_w // 2
        y_min = center_y - max_h // 2
        x_max = x_min + max_w
        y_max = y_min + max_h

    T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float32)
    H_expanded = T @ H
    canvas_w, canvas_h = x_max - x_min, y_max - y_min

    warped = cv2.warpPerspective(
        src, H_expanded, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR
    )

    white = np.ones((sh, sw), dtype=np.uint8) * 255
    mask = cv2.warpPerspective(
        white, H_expanded, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR
    )
    mask = (mask > 0).astype(np.float32)

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    dst_cx = -x_min
    dst_cy = -y_min
    src_dy = max(0, -dst_cy)
    src_dx = max(0, -dst_cx)
    dst_dy = max(0, dst_cy)
    dst_dx = max(0, dst_cx)
    copy_h = min(dh - src_dy, canvas_h - dst_dy)
    copy_w = min(dw - src_dx, canvas_w - dst_dx)
    if copy_h > 0 and copy_w > 0:
        canvas[dst_dy : dst_dy + copy_h, dst_dx : dst_dx + copy_w] = dst[
            src_dy : src_dy + copy_h, src_dx : src_dx + copy_w
        ]

    overlay = (warped * 0.5 + canvas * 0.5).astype(np.uint8)
    return overlay


def plot_pair(
    name_a: str,
    name_b: str,
    img_a: np.ndarray,
    img_b: np.ndarray,
    iou_lg: float,
    kp0_lg: np.ndarray,
    kp1_lg: np.ndarray,
    H_lg: np.ndarray | None,
    iou_sift: float,
    pts_a_sift: np.ndarray,
    pts_b_sift: np.ndarray,
    good_sift: list,
    H_sift: np.ndarray | None,
    out_path: str,
):
    """Create 3-row plot: LG matches / SIFT matches / warped overlays."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(18, 18))

    img_a_rgb = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)
    img_b_rgb = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)

    # Row 1: LightGlue matches
    axes[0, 0].imshow(img_a_rgb)
    if len(kp0_lg) > 0:
        axes[0, 0].scatter(kp0_lg[:, 0], kp0_lg[:, 1], s=3, c="lime", marker="x")
    axes[0, 0].set_title(f"LightGlue Image A ({len(kp0_lg)} matches, IoU={iou_lg:.3f})")
    axes[0, 0].axis("off")

    axes[1, 0].imshow(img_b_rgb)
    if len(kp1_lg) > 0:
        axes[1, 0].scatter(kp1_lg[:, 0], kp1_lg[:, 1], s=3, c="lime", marker="x")
    axes[1, 0].set_title("LightGlue Image B")
    axes[1, 0].axis("off")

    # Row 2: SIFT matches (resized coords)
    resized_a = _resize_for_sift(img_a)
    resized_b = _resize_for_sift(img_b)
    resized_a_rgb = cv2.cvtColor(resized_a, cv2.COLOR_BGR2RGB)
    resized_b_rgb = cv2.cvtColor(resized_b, cv2.COLOR_BGR2RGB)

    axes[0, 1].imshow(resized_a_rgb)
    if len(pts_a_sift) > 0:
        axes[0, 1].scatter(
            pts_a_sift[:, 0], pts_a_sift[:, 1], s=3, c="yellow", marker="x"
        )
    axes[0, 1].set_title(f"SIFT Image A ({len(good_sift)} matches, IoU={iou_sift:.3f})")
    axes[0, 1].axis("off")

    axes[1, 1].imshow(resized_b_rgb)
    if len(pts_b_sift) > 0:
        axes[1, 1].scatter(
            pts_b_sift[:, 0], pts_b_sift[:, 1], s=3, c="yellow", marker="x"
        )
    axes[1, 1].set_title("SIFT Image B")
    axes[1, 1].axis("off")

    # Row 3: Warped overlays
    if H_lg is not None:
        overlay_lg = warp_overlay(img_a, img_b, H_lg)
        axes[2, 0].imshow(cv2.cvtColor(overlay_lg, cv2.COLOR_BGR2RGB))
        axes[2, 0].set_title(
            f"LightGlue warp ({len(kp0_lg)} matches, IoU={iou_lg:.3f})"
        )
    else:
        axes[2, 0].imshow(img_b_rgb)
        axes[2, 0].set_title("LightGlue warp (no homography)")
    axes[2, 0].axis("off")

    if H_sift is not None:
        overlay_sift = warp_overlay(
            _resize_for_sift(img_a), _resize_for_sift(img_b), H_sift
        )
        axes[2, 1].imshow(cv2.cvtColor(overlay_sift, cv2.COLOR_BGR2RGB))
        axes[2, 1].set_title(
            f"SIFT warp ({len(good_sift)} matches, IoU={iou_sift:.3f})"
        )
    else:
        axes[2, 1].imshow(resized_b_rgb)
        axes[2, 1].set_title("SIFT warp (no homography)")
    axes[2, 1].axis("off")

    fig.suptitle(
        f"{name_a} <-> {name_b}\nLG matches(green) | SIFT matches(yellow) | Warped overlays",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"  -> saved: {out_path}")


def essential_overlay(rect_a: np.ndarray, rect_b: np.ndarray) -> np.ndarray:
    """Direct alpha overlay of two rectified images.

    After stereo rectification with CALIB_ZERO_DISPARITY, both images share
    the same coordinate space and corresponding features lie on the same
    horizontal scanlines.  A simple 50/50 blend reveals alignment:
    well-aligned regions look continuous, parallax shifts show ghosting.
    """
    return (rect_a.astype(np.float32) * 0.5 + rect_b.astype(np.float32) * 0.5).astype(
        np.uint8
    )


def plot_essential_pair(
    name_a: str,
    name_b: str,
    img_a: np.ndarray,
    img_b: np.ndarray,
    rect_a: np.ndarray,
    rect_b: np.ndarray,
    iou: float,
    n_inliers: int,
    t_ms: float,
    out_path: str,
):
    """Create 3-row comparison: originals / rectified / blended overlay."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overlay = essential_overlay(rect_a, rect_b)

    fig, axes = plt.subplots(3, 2, figsize=(16, 14))

    img_a_rgb = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)
    img_b_rgb = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)

    axes[0, 0].imshow(img_a_rgb)
    axes[0, 0].set_title(f"Original A ({name_a})")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(img_b_rgb)
    axes[0, 1].set_title(f"Original B ({name_b})")
    axes[0, 1].axis("off")

    rect_a_rgb = cv2.cvtColor(rect_a, cv2.COLOR_BGR2RGB)
    rect_b_rgb = cv2.cvtColor(rect_b, cv2.COLOR_BGR2RGB)
    axes[1, 0].imshow(rect_a_rgb)
    axes[1, 0].set_title("Rectified A")
    axes[1, 0].axis("off")
    axes[1, 1].imshow(rect_b_rgb)
    axes[1, 1].set_title("Rectified B")
    axes[1, 1].axis("off")

    axes[2, 0].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[2, 0].set_title("Blended Overlay (A → B)")
    axes[2, 0].axis("off")
    axes[2, 1].axis("off")

    fig.suptitle(
        f"{name_a} <-> {name_b} | IoU={iou:.3f} | {n_inliers} inliers | {t_ms:.0f}ms",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"  -> saved: {out_path}")


def print_summary(results: list[dict]) -> None:
    """Print benchmark summary table (homography mode)."""
    print()
    print("=" * 108)
    print(
        f"{'Pair':<40s} {'SIFT IoU':>10s} {'LG IoU':>10s} {'Delta':>8s} "
        f"{'LG m':>6s} {'SIFT m':>7s} "
        f"{'SIFT ms':>8s} {'LG ms':>7s}"
    )
    print("-" * 108)
    for r in results:
        print(
            f"{r['pair']:<40s} "
            f"{r['iou_sift']:>10.4f} "
            f"{r['iou_lg']:>10.4f} "
            f"{r['delta']:>+8.4f} "
            f"{r['matches_lg']:>6d} "
            f"{r['matches_sift']:>7d} "
            f"{r['t_sift_ms']:>7.0f}ms "
            f"{r['t_lg_ms']:>6.0f}ms"
        )
    print()
    print(
        f"SIFT avg: {sum(r['t_sift_ms'] for r in results) / len(results):.0f}ms | "
        f"LG avg:   {sum(r['t_lg_ms'] for r in results) / len(results):.0f}ms"
    )


def print_essential_summary(results: list[dict]) -> None:
    """Print benchmark summary table (essential rectification mode)."""
    print()
    print("=" * 78)
    print(
        f"{'Pair':<40s} {'IoU':>8s} {'Inliers':>8s} {'Ms':>8s} {'OK':>4s}"
    )
    print("-" * 78)
    for r in results:
        print(
            f"{r['pair']:<40s} "
            f"{r['iou']:>8.4f} "
            f"{r['n_inliers']:>6d} "
            f"{r['t_ms']:>6.0f}ms "
            f"{'OK' if r['success'] else '---':>4s}"
        )
    succeeded = [r for r in results if r["success"]]
    if succeeded:
        print()
        print(
            f"Success: {len(succeeded)}/{len(results)} | "
            f"Avg time: {sum(r['t_ms'] for r in succeeded) / len(succeeded):.0f}ms | "
            f"Avg IoU: {sum(r['iou'] for r in succeeded) / len(succeeded):.4f}"
        )


import json as _json


def save_results(results: list[dict], output_dir: Path) -> Path:
    """Save benchmark results to a JSON file in the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "bench_results.json"
    with open(path, "w") as f:
        _json.dump(results, f, indent=2)
    print(f"\nResults saved: {path}")
    return path
