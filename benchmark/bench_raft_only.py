"""RAFT-only analysis: optical flow, homography IoU, and visualization."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models.optical_flow as optical_flow
import torchvision.transforms.functional as F  # noqa: N812


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_raft(device: torch.device):
    """Load RAFT-Large model, returns (model, transforms)."""
    weights = optical_flow.Raft_Large_Weights.DEFAULT
    model = optical_flow.raft_large(weights=weights).to(device)
    model.eval()
    return model, weights.transforms()


def preprocess_for_raft(
    img_a: np.ndarray,
    img_b: np.ndarray,
    device: torch.device,
    max_size: int = 640,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Resize to max_size on long side, convert to normalized RGB tensors.

    Returns (tensor_a, tensor_b, scale_factor).
    """
    h, w = img_a.shape[:2]
    scale = max_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)

    img_a_r = cv2.resize(img_a, (new_w, new_h), interpolation=cv2.INTER_AREA)
    img_b_r = cv2.resize(img_b, (new_w, new_h), interpolation=cv2.INTER_AREA)

    img_a_rgb = cv2.cvtColor(img_a_r, cv2.COLOR_BGR2RGB)
    img_b_rgb = cv2.cvtColor(img_b_r, cv2.COLOR_BGR2RGB)

    t_a = torch.from_numpy(img_a_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    t_b = torch.from_numpy(img_b_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0

    return t_a.to(device), t_b.to(device), scale


def sample_keypoints_from_flow(
    flow: np.ndarray,
    h: int,
    w: int,
    n_samples: int = 2000,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample uniform grid points and get correspondences from flow field.

    Returns (kp0, kp1, match_ratio) where match_ratio is the fraction of
    sampled grid points whose flow correspondences land inside the frame.
    """
    y_coords = np.linspace(5, h - 6, int(np.sqrt(n_samples))).astype(int)
    x_coords = np.linspace(5, w - 6, int(np.sqrt(n_samples))).astype(int)
    xx, yy = np.meshgrid(x_coords, y_coords)
    kp0 = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)

    kp0_int = kp0.astype(int)
    flow_at_kp = flow[kp0_int[:, 1], kp0_int[:, 0]]
    kp1 = kp0 + flow_at_kp

    valid = (kp1[:, 0] >= 0) & (kp1[:, 0] < w) & (kp1[:, 1] >= 0) & (kp1[:, 1] < h)
    total = len(kp0)
    match_ratio = float(valid.sum()) / total if total > 0 else 0.0
    return kp0[valid], kp1[valid], match_ratio


def compute_homography_iou(
    kp0: np.ndarray, kp1: np.ndarray, w: int, h: int
) -> tuple[float, np.ndarray | None]:
    """Estimate homography from point pairs and compute IoU."""
    from shapely.geometry import Polygon

    if len(kp0) < 4:
        return 0.0, None

    H, _ = cv2.findHomography(kp0, kp1, cv2.USAC_MAGSAC, 3.0)  # noqa: N806
    if H is None:
        return 0.0, None

    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32).reshape(
        -1, 1, 2
    )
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

    return iou, H


def _extract_flow_field(
    model,
    t_a: torch.Tensor,
    t_b: torch.Tensor,
    transforms,
    orig_h: int,
    orig_w: int,
    new_h: int,
    new_w: int,
) -> np.ndarray:
    """Run RAFT on a pair and return upscaled flow at (H, W, 2)."""
    t_a, t_b = transforms(t_a, t_b)
    with torch.no_grad():
        flows = model(t_a, t_b)
        flow = flows[-1]

    flow = F.resize(flow, [orig_h, orig_w], antialias=False)
    flow = flow.cpu().numpy()[0].transpose(1, 2, 0)
    flow[:, :, 0] *= orig_w / new_w
    flow[:, :, 1] *= orig_h / new_h
    return flow


def run_raft(
    img_a: np.ndarray,
    img_b: np.ndarray,
    model,
    transforms,
    device: torch.device,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray | None,
    dict[str, float],
    float,
]:
    """Run RAFT forward (A→B), return (flow, kp0, kp1, iou, H, flow_stats, match_ratio).

    flow is at original resolution (H, W, 2). match_ratio is the fraction of
    sampled grid points whose flow correspondences land inside the frame.
    """
    orig_h, orig_w = img_a.shape[:2]
    t_a, t_b, _ = preprocess_for_raft(img_a, img_b, device)
    new_h, new_w = t_a.shape[2:]

    flow = _extract_flow_field(
        model,
        t_a,
        t_b,
        transforms,
        orig_h,
        orig_w,
        new_h,
        new_w,
    )

    flow_magnitudes = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
    flat_mags = flow_magnitudes.ravel()
    hist, bin_edges = np.histogram(flat_mags, bins=64)
    mode_bin = bin_edges[np.argmax(hist) : np.argmax(hist) + 2].mean()
    flow_stats = {
        "mean_flow": float(np.mean(flow_magnitudes)),
        "median_flow": float(np.median(flow_magnitudes)),
        "mode_flow": float(mode_bin),
        "max_flow": float(np.max(flow_magnitudes)),
    }

    kp0, kp1, match_ratio = sample_keypoints_from_flow(flow, orig_h, orig_w)
    iou, H = compute_homography_iou(kp0, kp1, orig_w, orig_h)  # noqa: N806

    return flow, kp0, kp1, iou, H, flow_stats, match_ratio


def draw_flow_field(
    img: np.ndarray,
    flow: np.ndarray,
    step: int = 20,
) -> np.ndarray:
    """Draw optical flow arrows on image. Returns RGB numpy array.

    Samples every `step`-th pixel with arrows for direction and color for magnitude.
    Arrow lengths are clamped to `step` pixels to avoid overlap.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    ys = list(range(step // 2, h, step))
    xs = list(range(step // 2, w, step))
    grid_x, grid_y = np.meshgrid(xs, ys)
    px = grid_x.ravel()
    py = grid_y.ravel()

    fu = flow[py, px, 0]
    fv = flow[py, px, 1]
    mags = np.sqrt(fu**2 + fv**2)

    # Clamp arrow lengths so arrows don't overlap
    max_len = step * 0.45
    scales = np.where(mags > 0, np.minimum(mags, max_len) / mags, 0)
    du = fu * scales
    dv = -fv * scales  # flip y: image y goes down, plot y goes up

    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100)
    ax.imshow(img_rgb)
    ax.quiver(
        px,
        py,
        du,
        dv,
        mags,
        cmap="viridis",
        pivot="middle",
        width=0.008,
        minshaft=2,
    )
    ax.axis("off")
    fig.tight_layout(pad=0)

    buf = Path("/tmp/_flow_frame.png")
    fig.savefig(buf, dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    result = cv2.imread(str(buf), cv2.IMREAD_COLOR)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


def warp_overlay(src: np.ndarray, dst: np.ndarray, H: np.ndarray) -> np.ndarray:  # noqa: N803
    """Warp src onto expanded canvas that fits both warped src and dst, then blend.

    Adapted from bench_helpers.py warp_overlay.
    """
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

    T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float32)  # noqa: N806
    H_exp = T @ H  # noqa: N806
    canvas_w, canvas_h = x_max - x_min, y_max - y_min

    warped = cv2.warpPerspective(
        src, H_exp, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR
    )

    white = np.ones((sh, sw), dtype=np.uint8) * 255
    mask = cv2.warpPerspective(
        white, H_exp, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR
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


def plot_pair_analysis(
    name_a: str,
    name_b: str,
    img_a: np.ndarray,
    img_b: np.ndarray,
    flow_ab: np.ndarray,
    flow_ba: np.ndarray,
    kp0: np.ndarray,
    kp1: np.ndarray,
    iou: float,
    H: np.ndarray | None,  # noqa: N803
    out_path: str,
    flow_stats: dict[str, float],
    flow_step: int = 20,
) -> None:
    """Create 6-panel plot:
    - Row 0: A/B images with keypoints + flow arrows
    - Row 1: A/B dense flow fields
    - Row 2: Perspective overlay + flow vector endpoint heatmap
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_a_rgb = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)
    img_b_rgb = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)

    # Use all keypoints (same density as bench_video_raft.py)
    kp0_disp = kp0
    kp1_disp = kp1

    # Flow at displayed keypoints (A→B), uniform arrow length
    max_side = max(img_a_rgb.shape)
    arrow_len = max_side / 64
    kp0_int = kp0_disp.astype(int)
    flow_at_0 = flow_ab[kp0_int[:, 1], kp0_int[:, 0]]
    mag_0 = np.sqrt(flow_at_0[:, 0] ** 2 + flow_at_0[:, 1] ** 2)
    safe_0 = np.where(mag_0 > 0, 1 / mag_0, 0)
    du_0 = flow_at_0[:, 0] * safe_0 * arrow_len
    dv_0 = -flow_at_0[:, 1] * safe_0 * arrow_len  # flip y

    # Flow at displayed keypoints (B→A), uniform arrow length
    kp1_int = kp1_disp.astype(int)
    flow_at_1 = flow_ba[kp1_int[:, 1], kp1_int[:, 0]]
    mag_1 = np.sqrt(flow_at_1[:, 0] ** 2 + flow_at_1[:, 1] ** 2)
    safe_1 = np.where(mag_1 > 0, 1 / mag_1, 0)
    du_1 = flow_at_1[:, 0] * safe_1 * arrow_len
    dv_1 = -flow_at_1[:, 1] * safe_1 * arrow_len

    # Dense flow field images
    flow_a = draw_flow_field(img_a, flow_ab, step=flow_step)
    flow_b = draw_flow_field(img_b, flow_ba, step=flow_step)

    # Perspective overlay
    overlay = cv2.cvtColor(
        warp_overlay(img_a, img_b, H) if H is not None else img_b,
        cv2.COLOR_BGR2RGB,
    )

    # Flow vector endpoint heatmap: align all vectors to origin
    flow_uv = flow_ab.reshape(-1, 2)
    flow_mags_flat = np.sqrt(flow_uv[:, 0] ** 2 + flow_uv[:, 1] ** 2)
    endpoints = flow_uv[flow_mags_flat > 0.5]

    fig, axes = plt.subplots(3, 2, figsize=(14, 18))

    # Row 0: Image A with keypoints + flow arrows
    axes[0, 0].imshow(img_a_rgb)
    axes[0, 0].scatter(
        kp0_disp[:, 0],
        kp0_disp[:, 1],
        s=3,
        c="lime",
        marker="x",
        zorder=3,
    )
    axes[0, 0].quiver(
        kp0_disp[:, 0],
        kp0_disp[:, 1],
        du_0,
        dv_0,
        mag_0,
        cmap="viridis",
        pivot="tail",
        scale=1,
        scale_units="xy",
        width=0.006,
        minshaft=2,
        zorder=2,
    )
    axes[0, 0].set_title(f"Image A — Keypoints + Flow\n({name_a})")
    axes[0, 0].axis("off")

    # Row 0: Image B with keypoints + flow arrows
    axes[0, 1].imshow(img_b_rgb)
    axes[0, 1].scatter(
        kp1_disp[:, 0],
        kp1_disp[:, 1],
        s=3,
        c="lime",
        marker="x",
        zorder=3,
    )
    axes[0, 1].quiver(
        kp1_disp[:, 0],
        kp1_disp[:, 1],
        du_1,
        dv_1,
        mag_1,
        cmap="viridis",
        pivot="tail",
        scale=1,
        scale_units="xy",
        width=0.006,
        minshaft=2,
        zorder=2,
    )
    axes[0, 1].set_title(f"Image B — Keypoints + Flow\n({name_b})")
    axes[0, 1].axis("off")

    # Row 1: Dense flow field on A
    axes[1, 0].imshow(flow_a)
    axes[1, 0].set_title("A — Dense Flow Field")
    axes[1, 0].axis("off")

    # Row 1: Dense flow field on B
    axes[1, 1].imshow(flow_b)
    axes[1, 1].set_title("B — Dense Flow Field")
    axes[1, 1].axis("off")

    # Row 2, col 0: Perspective overlay
    axes[2, 0].imshow(overlay)
    axes[2, 0].set_title(f"Perspective Overlay\n(IoU={iou:.3f})")
    axes[2, 0].axis("off")

    # Row 2, col 1: Flow vector endpoint heatmap
    ax_hm = axes[2, 1]
    if len(endpoints) > 0:
        xx = endpoints[:, 0]  # horizontal (u)
        yy = -endpoints[:, 1]  # vertical (v), flipped to plot coords
        density, xedges, yedges = np.histogram2d(xx, yy, bins=64)
        extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
        ax_hm.imshow(
            density.T,
            extent=extent,
            origin="lower",
            cmap="hot",
            aspect="equal",
        )
        ax_hm.axhline(0, color="white", linewidth=0.5, alpha=0.5)
        ax_hm.axvline(0, color="white", linewidth=0.5, alpha=0.5)
    ax_hm.set_title(
        f"Flow Vector Endpoint Heatmap\n"
        f"mean={flow_stats['mean_flow']:.1f}, "
        f"med={flow_stats['median_flow']:.1f}, "
        f"mode={flow_stats['mode_flow']:.1f}, "
        f"max={flow_stats['max_flow']:.1f}px"
    )
    ax_hm.set_xlabel("dx (pixels)")
    ax_hm.set_ylabel("dy (pixels)")

    fig.suptitle(
        f"{name_a} <-> {name_b} | RAFT | {len(kp0)} matches | IoU={iou:.3f}",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_flow_statistics(results: list[dict], output_dir: Path) -> None:
    """Plot flow statistics and IoU curves over time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pair_indices = list(range(1, len(results) + 1))
    flow_means = [r["flow_mean"] for r in results]
    flow_medians = [r["flow_median"] for r in results]
    flow_modes = [r["flow_mode"] for r in results]
    flow_maxes = [r["flow_max"] for r in results]
    iou_vals = [r["iou"] for r in results]
    match_ratios = [r["match_ratio"] for r in results]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 14))

    ax1.plot(
        pair_indices,
        flow_means,
        "o-",
        linewidth=2,
        markersize=6,
        label="Mean Flow",
    )
    ax1.plot(
        pair_indices,
        flow_medians,
        "s-",
        linewidth=2,
        markersize=6,
        label="Median Flow",
    )
    ax1.plot(
        pair_indices,
        flow_modes,
        "d-",
        linewidth=2,
        markersize=6,
        label="Mode Flow",
    )
    ax1.plot(
        pair_indices,
        flow_maxes,
        "^-",
        linewidth=2,
        markersize=6,
        label="Max Flow",
    )
    ax1.set_xlabel("Frame Pair Index", fontsize=12)
    ax1.set_ylabel("Flow Magnitude (pixels)", fontsize=12)
    ax1.set_title("Optical Flow Statistics Over Time", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        pair_indices,
        iou_vals,
        "o-",
        linewidth=2,
        markersize=6,
        color="green",
        label="RAFT IoU",
    )
    ax2.set_xlabel("Frame Pair Index", fontsize=12)
    ax2.set_ylabel("IoU", fontsize=12)
    ax2.set_title("RAFT IoU Over Time", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0, top=1)

    ax3.plot(
        pair_indices,
        match_ratios,
        "D-",
        linewidth=2,
        markersize=6,
        color="purple",
        label="Match Ratio",
    )
    ax3.set_xlabel("Frame Pair Index", fontsize=12)
    ax3.set_ylabel("Match Ratio", fontsize=12)
    ax3.set_title("RAFT Flow Match Ratio Over Time", fontsize=14, fontweight="bold")
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(bottom=0, top=1)

    fig.tight_layout()
    output_path = output_dir / "flow_statistics.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Flow statistics plot saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="RAFT-only frame analysis")
    parser.add_argument("video", help="Path to input video")
    parser.add_argument(
        "-s",
        "--frame-skip",
        type=int,
        default=30,
        help="Compare every Nth frame (default: 30)",
    )
    parser.add_argument(
        "-o", "--output-dir", type=str, required=True, help="Output dir for plots"
    )
    parser.add_argument(
        "--max-pairs", type=int, default=0, help="Limit to first N pairs (0 = no limit)"
    )
    parser.add_argument(
        "--flow-step",
        type=int,
        default=20,
        help="Flow arrow sampling step (default: 20)",
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video: {args.video}")
    print(f"  Frames: {total}, FPS: {fps:.1f}, skip: {args.frame_skip}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Device: {device}")
    print("Loading RAFT model...")
    t0 = time.time()
    model, transforms = load_raft(device)
    print(f"Loaded in {time.time() - t0:.1f}s\n")

    prev_frame = None
    prev_label = None
    results = []
    pair_idx = 0
    extracted = 0
    cap_frame = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if cap_frame % args.frame_skip == 0:
            label = f"frame_{extracted:06d}"
            if prev_frame is not None:
                if args.max_pairs == 0 or pair_idx < args.max_pairs:
                    t_start = time.time()
                    flow_ab, kp0, kp1, iou, H, flow_stats, match_ratio = run_raft(  # noqa: N806
                        prev_frame,
                        frame,
                        model,
                        transforms,
                        device,
                    )
                    # Compute backward flow (B→A) for visualization
                    t_b_rev, t_a_rev, _ = preprocess_for_raft(frame, prev_frame, device)
                    new_h, new_w = t_b_rev.shape[2:]
                    flow_ba = _extract_flow_field(
                        model,
                        t_b_rev,
                        t_a_rev,
                        transforms,
                        prev_frame.shape[0],
                        prev_frame.shape[1],
                        new_h,
                        new_w,
                    )
                    t_ms = (time.time() - t_start) * 1000

                    flow_str = (
                        f"flow(mean/med/mode/max): {flow_stats['mean_flow']:.1f}/"
                        f"{flow_stats['median_flow']:.1f}/"
                        f"{flow_stats['mode_flow']:.1f}/"
                        f"{flow_stats['max_flow']:.1f}px"
                    )
                    print(
                        f"[{pair_idx + 1:>3d}] "
                        f"{prev_label:20s} <-> {label:20s} | "
                        f"IoU={iou:.4f} | {len(kp0):3d} pts | "
                        f"match={match_ratio:.3f} | "
                        f"{t_ms:6.0f}ms | {flow_str}"
                    )

                    plot_pair_analysis(
                        prev_label,
                        label,
                        prev_frame,
                        frame,
                        flow_ab,
                        flow_ba,
                        kp0,
                        kp1,
                        iou,
                        H,
                        str(output_dir / f"{prev_label}<->{label}.jpg"),
                        flow_stats,
                        args.flow_step,
                    )

                    results.append(
                        {
                            "pair": f"{prev_label} <-> {label}",
                            "iou": iou,
                            "matches": len(kp0),
                            "match_ratio": match_ratio,
                            "t_ms": t_ms,
                            "flow_mean": flow_stats["mean_flow"],
                            "flow_median": flow_stats["median_flow"],
                            "flow_mode": flow_stats["mode_flow"],
                            "flow_max": flow_stats["max_flow"],
                        }
                    )

                pair_idx += 1
                if args.max_pairs > 0 and pair_idx >= args.max_pairs:
                    cap.release()
                    break

            prev_frame = frame
            prev_label = label
            extracted += 1

        cap_frame += 1

    cap.release()

    if not results:
        print("No pairs processed.")
        return

    # Summary table
    print()
    print("=" * 100)
    print(
        f"{'Pair':<40s} {'IoU':>8s} {'Pts':>6s} {'Match':>7s} "
        f"{'Ms':>7s} {'Mean':>7s} {'Median':>7s} {'Mode':>7s} {'Max':>7s}"
    )
    print("-" * 100)
    for r in results:
        print(
            f"{r['pair']:<40s} "
            f"{r['iou']:>8.4f} "
            f"{r['matches']:>6d} "
            f"{r['match_ratio']:>7.3f} "
            f"{r['t_ms']:>6.0f}ms "
            f"{r['flow_mean']:>7.1f} "
            f"{r['flow_median']:>7.1f} "
            f"{r['flow_mode']:>7.1f} "
            f"{r['flow_max']:>7.1f}"
        )
    print("=" * 100)

    avg_ms = sum(r["t_ms"] for r in results) / len(results)
    avg_iou = sum(r["iou"] for r in results) / len(results)
    avg_match = sum(r["match_ratio"] for r in results) / len(results)
    print(f"Avg: {avg_ms:.0f}ms/pair, IoU={avg_iou:.4f}, match={avg_match:.3f}")
    print(f"Plots: {output_dir}")

    # Plot flow statistics curve
    plot_flow_statistics(results, output_dir)

    # Save results
    import json

    json_path = output_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results: {json_path}")


if __name__ == "__main__":
    main()
