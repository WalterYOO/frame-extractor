"""Benchmark RAFT optical flow vs SIFT on adjacent frames streamed from a video (no disk I/O)."""  # noqa: E501

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models.optical_flow as optical_flow
import torchvision.transforms.functional as F  # noqa: N812
from bench_helpers import (
    get_device,
    plot_pair,
    print_summary,
    save_results,
    sift_match,
)


def load_raft(device: torch.device):
    """Load RAFT-Large model from torchvision, returns (model, transforms)."""
    weights = optical_flow.Raft_Large_Weights.DEFAULT
    model = optical_flow.raft_large(weights=weights).to(device)
    model.eval()
    transforms = weights.transforms()
    return model, transforms


def preprocess_for_raft(
    img_a: np.ndarray, img_b: np.ndarray, device: torch.device, max_size: int = 640
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Convert OpenCV BGR images to RAFT input tensors (normalized RGB).

    Images are resized to max_size on the long side for memory efficiency.

    Returns
    -------
    img_a_t, img_b_t : Resized tensors
    scale_h, scale_w : Scaling factors from original to resized
    """
    h, w = img_a.shape[:2]

    # Resize images to max_size on the long side
    scale = max_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)

    # Resize
    img_a_resized = cv2.resize(img_a, (new_w, new_h), interpolation=cv2.INTER_AREA)
    img_b_resized = cv2.resize(img_b, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # BGR -> RGB
    img_a_rgb = cv2.cvtColor(img_a_resized, cv2.COLOR_BGR2RGB)
    img_b_rgb = cv2.cvtColor(img_b_resized, cv2.COLOR_BGR2RGB)

    # numpy (H, W, 3) -> torch (3, H, W)
    img_a_t = torch.from_numpy(img_a_rgb).permute(2, 0, 1).float() / 255.0
    img_b_t = torch.from_numpy(img_b_rgb).permute(2, 0, 1).float() / 255.0

    # Add batch dimension
    img_a_t = img_a_t.unsqueeze(0).to(device)
    img_b_t = img_b_t.unsqueeze(0).to(device)

    return img_a_t, img_b_t, scale, scale


def sample_keypoints_from_flow(
    flow: np.ndarray,
    h: int,
    w: int,
    n_samples: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample keypoints uniformly and get correspondences from flow field.

    Returns
    -------
    kp0 : (N, 2) array of points in image A
    kp1 : (N, 2) array of corresponding points in image B
    """
    # Generate uniform grid of points
    y_coords = np.linspace(5, h - 6, int(np.sqrt(n_samples))).astype(int)
    x_coords = np.linspace(5, w - 6, int(np.sqrt(n_samples))).astype(int)
    xx, yy = np.meshgrid(x_coords, y_coords)
    kp0 = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)

    # Get flow vectors at these points
    kp0_int = kp0.astype(int)
    flow_at_kp = flow[kp0_int[:, 1], kp0_int[:, 0]]

    # Compute corresponding points in image B
    kp1 = kp0 + flow_at_kp

    # Filter out points that go out of bounds
    valid = (kp1[:, 0] >= 0) & (kp1[:, 0] < w) & (kp1[:, 1] >= 0) & (kp1[:, 1] < h)
    kp0 = kp0[valid]
    kp1 = kp1[valid]

    return kp0, kp1


def raft_match(
    img_a: np.ndarray,
    img_b: np.ndarray,
    model,
    transforms,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None, dict[str, float]]:
    """Run RAFT optical flow matching, return (iou, kp0, kp1, homography, flow_stats).

    RAFT estimates dense optical flow from image A to image B. We sample
    a sparse set of points from this flow field and use them to compute
    a homography, just like in lightglue_match.

    flow_stats contains:
        - mean_flow: average pixel displacement
        - median_flow: median pixel displacement
        - max_flow: maximum pixel displacement
    """
    orig_h, orig_w = img_a.shape[:2]

    # Preprocess with resizing
    img_a_t, img_b_t, _, _ = preprocess_for_raft(img_a, img_b, device)
    new_h, new_w = img_a_t.shape[2:]

    # Apply transforms
    img_a_t, img_b_t = transforms(img_a_t, img_b_t)

    # Run RAFT
    with torch.no_grad():
        # RAFT returns list of flows (coarse to fine), last is finest
        flows = model(img_a_t, img_b_t)
        flow = flows[-1]

    # Resize flow back to original resolution and scale the flow vectors
    flow = F.resize(flow, [orig_h, orig_w], antialias=False)
    flow = flow.cpu().numpy()[0].transpose(1, 2, 0)  # (2, H, W) -> (H, W, 2)
    # Scale flow vectors since we resized the image
    flow[:, :, 0] *= orig_w / new_w
    flow[:, :, 1] *= orig_h / new_h

    # Calculate flow statistics
    flow_magnitudes = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
    flow_stats = {
        "mean_flow": float(np.mean(flow_magnitudes)),
        "median_flow": float(np.median(flow_magnitudes)),
        "max_flow": float(np.max(flow_magnitudes)),
    }

    # Sample keypoints from flow field
    kp0, kp1 = sample_keypoints_from_flow(flow, orig_h, orig_w, n_samples=2000)

    H = None  # noqa: N806
    iou = 0.0
    if len(kp0) >= 4:
        from shapely.geometry import Polygon

        H, _ = cv2.findHomography(kp0, kp1, cv2.USAC_MAGSAC, 3.0)  # noqa: N806
        if H is not None:
            corners = np.array(
                [[0, 0], [orig_w, 0], [orig_w, orig_h], [0, orig_h]], dtype=np.float32
            ).reshape(-1, 1, 2)
            warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
            poly_frame = Polygon([(0, 0), (orig_w, 0), (orig_w, orig_h), (0, orig_h)])
            poly_proj = Polygon(warped)
            if not poly_proj.is_valid:
                from shapely.ops import unary_union

                poly_proj = unary_union(poly_proj.boundary).buffer(0)

            if poly_proj.is_valid and poly_frame.intersects(poly_proj):
                intersection = poly_frame.intersection(poly_proj).area
                union = poly_frame.union(poly_proj).area
                iou = intersection / union if union > 0 else 0.0

    return iou, kp0, kp1, H, flow_stats


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark RAFT vs SIFT on adjacent video frames (streaming)",
    )
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument(
        "-s",
        "--frame-skip",
        type=int,
        default=30,
        help="Compare every Nth frame (default: 30, ~1/sec for 30fps video)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Output dir for plots (optional, skipped if omitted)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip plot generation to save time",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=0,
        help="Limit to first N pairs (0 = no limit)",
    )
    args = parser.parse_args()

    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video: {args.video}")
    print(f"  Total frames: {total}, FPS: {fps:.1f}")
    print(f"  Frame skip: {args.frame_skip}")
    est_frames = (total + args.frame_skip - 1) // args.frame_skip
    est_pairs = est_frames - 1
    print(f"  Est. frames: {est_frames}, pairs: {est_pairs}")

    plots_dir = None
    if args.output_dir and not args.no_plot:
        plots_dir = Path(args.output_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    device = get_device()
    print(f"Device: {device}")
    print("=== Loading RAFT model ===")
    t0 = time.time()
    model, transforms = load_raft(device)
    print(f"Model loaded in {time.time() - t0:.1f}s\n")

    # Stream frames: keep a sliding window of 2
    prev_frame = None
    prev_label = None
    results = []
    pair_idx = 0
    extracted = 0  # number of frames extracted (logical index)
    cap_frame = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if cap_frame % args.frame_skip == 0:
            label = f"frame_{extracted:06d}"
            if prev_frame is not None:
                # Only process if we have a pair
                if args.max_pairs == 0 or pair_idx < args.max_pairs:
                    # SIFT
                    t_sift = time.time()
                    iou_sift, pts_a_s, pts_b_s, good_s, H_sift = sift_match(  # noqa: N806
                        prev_frame, frame
                    )
                    t_sift_ms = (time.time() - t_sift) * 1000

                    # RAFT
                    t_raft = time.time()
                    iou_raft, kp0_raft, kp1_raft, H_raft, flow_stats = raft_match(  # noqa: N806
                        prev_frame,
                        frame,
                        model,
                        transforms,
                        device,
                    )
                    t_raft_ms = (time.time() - t_raft) * 1000

                    delta = abs(iou_raft - iou_sift)
                    flow_str = (
                        f"flow(mean/med/max): {flow_stats['mean_flow']:.1f}/"
                        f"{flow_stats['median_flow']:.1f}/{flow_stats['max_flow']:.1f}px"
                    )
                    print(
                        f"[{pair_idx + 1:>3d}] "
                        f"{prev_label:20s} <-> {label:20s} | "
                        f"SIFT: IoU={iou_sift:.4f} ({len(good_s):3d} m, {t_sift_ms:5.0f}ms) | "  # noqa: E501
                        f"RAFT: IoU={iou_raft:.4f} ({len(kp0_raft):3d} m, {t_raft_ms:5.0f}ms) | "  # noqa: E501
                        f"{flow_str} | delta={delta:.3f}"
                    )

                    # Plot
                    if plots_dir and not args.no_plot:
                        plot_pair(
                            prev_label,
                            label,
                            prev_frame,
                            frame,
                            iou_raft,
                            kp0_raft,
                            kp1_raft,
                            H_raft,
                            iou_sift,
                            pts_a_s,
                            pts_b_s,
                            good_s,
                            H_sift,
                            str(plots_dir / f"{prev_label}<->{label}.jpg"),
                        )

                    results.append(
                        {
                            "pair": f"{prev_label} <-> {label}",
                            "iou_sift": iou_sift,
                            "iou_lg": iou_raft,  # keep key as "iou_lg" for compatibility  # noqa: E501
                            "delta": iou_raft - iou_sift,
                            "matches_lg": len(kp0_raft),
                            "matches_sift": len(good_s),
                            "t_sift_ms": t_sift_ms,
                            "t_lg_ms": t_raft_ms,
                            "flow_mean": flow_stats["mean_flow"],
                            "flow_median": flow_stats["median_flow"],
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
        print("No pairs to compare.")
        return

    print_summary(results)

    # Print flow statistics summary
    print_flow_summary(results)

    # Plot flow statistics curve
    if plots_dir:
        plot_flow_statistics(results, plots_dir)

    # Save results to JSON
    if args.output_dir:
        save_results(results, Path(args.output_dir))
    if plots_dir:
        print(f"\nPlots: {plots_dir}")


def print_flow_summary(results: list[dict]) -> None:
    """Print flow statistics summary table."""
    print()
    print("=" * 110)
    print(
        f"{'Pair':<40s} {'Mean':>10s} {'Median':>10s} {'Max':>10s} "
        f"{'SIFT IoU':>10s} {'RAFT IoU':>10s} {'Delta':>10s}"
    )
    print("-" * 110)
    for r in results:
        print(
            f"{r['pair']:<40s} "
            f"{r['flow_mean']:>10.1f} "
            f"{r['flow_median']:>10.1f} "
            f"{r['flow_max']:>10.1f} "
            f"{r['iou_sift']:>10.4f} "
            f"{r['iou_lg']:>10.4f} "
            f"{r['delta']:>+10.4f}"
        )
    print()
    # Print overall statistics
    flow_means = [r["flow_mean"] for r in results]
    flow_medians = [r["flow_median"] for r in results]
    flow_maxes = [r["flow_max"] for r in results]
    print(
        f"{'Overall avg/min/max':<40s} "
        f"{sum(flow_means) / len(flow_means):>10.1f} "
        f"{sum(flow_medians) / len(flow_medians):>10.1f} "
        f"{sum(flow_maxes) / len(flow_maxes):>10.1f} "
        f"{'':>10s} {'':>10s} {'':>10s}"
    )
    print(
        f"{'Overall min':<40s} "
        f"{min(flow_means):>10.1f} "
        f"{min(flow_medians):>10.1f} "
        f"{min(flow_maxes):>10.1f} "
        f"{'':>10s} {'':>10s} {'':>10s}"
    )
    print(
        f"{'Overall max':<40s} "
        f"{max(flow_means):>10.1f} "
        f"{max(flow_medians):>10.1f} "
        f"{max(flow_maxes):>10.1f} "
        f"{'':>10s} {'':>10s} {'':>10s}"
    )
    print("=" * 110)


def plot_flow_statistics(results: list[dict], output_dir: Path) -> None:
    """Plot flow statistics curve over time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Extract data
    pair_indices = list(range(1, len(results) + 1))
    flow_means = [r["flow_mean"] for r in results]
    flow_medians = [r["flow_median"] for r in results]
    flow_maxes = [r["flow_max"] for r in results]
    iou_raft = [r["iou_lg"] for r in results]

    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # Plot flow statistics
    ax1.plot(
        pair_indices, flow_means, "o-", linewidth=2, markersize=6, label="Mean Flow"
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
        flow_maxes,
        "^-",
        linewidth=2,
        markersize=6,
        label="Max Flow",
    )
    ax1.set_xlabel("Frame Pair Index", fontsize=12)
    ax1.set_ylabel("Flow Magnitude (pixels)", fontsize=12)
    ax1.set_title(
        "RAFT Optical Flow Statistics Over Time", fontsize=14, fontweight="bold"
    )
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot RAFT IoU
    ax2.plot(
        pair_indices,
        iou_raft,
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

    fig.tight_layout()

    # Save plot
    output_path = output_dir / "flow_statistics.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFlow statistics plot saved: {output_path}")


if __name__ == "__main__":
    main()
