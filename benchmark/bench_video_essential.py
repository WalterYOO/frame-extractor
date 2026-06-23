"""Benchmark Essential Matrix rectification on adjacent video frames.

Pipeline per pair:
  LightGlue/SuperPoint matching → findEssentialMat → recoverPose →
  stereoRectify → initUndistortRectifyMap + remap → overlap IoU
"""

import argparse
import time
from pathlib import Path

import cv2
from bench_helpers import (
    essential_match,
    get_device,
    load_lightglue,
    plot_essential_pair,
    save_results,
)


def print_summary(results: list[dict]) -> None:
    """Print essential benchmark summary table."""
    print()
    print("=" * 78)
    print(f"{'Pair':<40s} {'IoU':>8s} {'Inliers':>8s} {'Ms':>8s} {'Status':>10s}")
    print("-" * 78)
    for r in results:
        print(
            f"{r['pair']:<40s} "
            f"{r['iou']:>8.4f} "
            f"{r['n_inliers']:>6d} "
            f"{r['t_ms']:>6.0f}ms "
            f"{'SKIP' if r['skipped'] else 'OK':>10s}"
        )
    essential_results = [r for r in results if not r["skipped"]]
    if essential_results:
        print()
        print(
            f"Essential: {len(essential_results)}/{len(results)} | "
            f"Skipped (high overlap): {len([r for r in results if r['skipped']])} | "
            f"Avg time: {sum(r['t_ms'] for r in essential_results) / len(essential_results):.0f}ms | "
            f"Avg IoU: {sum(r['iou'] for r in essential_results) / len(essential_results):.4f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Essential Matrix rectification on adjacent video frames",
    )
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument(
        "-s",
        "--frame-skip",
        type=int,
        default=30,
        help="Compare every Nth frame (default: 30)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Output dir for plots and JSON results",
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
    parser.add_argument(
        "--focal-length",
        type=float,
        default=-1,
        help="Camera focal length in pixels (default: auto max(w,h))",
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
        plots_dir = Path(args.output_dir) / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    device = get_device()
    print(f"Device: {device}")
    print("=== Loading LightGlue model ===")
    t0 = time.time()
    processor, model = load_lightglue(device)
    print(f"Model loaded in {time.time() - t0:.1f}s\n")

    # Stream frames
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
                    iou, rect_a, rect_b, _e, n_inliers = essential_match(
                        prev_frame,
                        frame,
                        processor,
                        model,
                        device,
                        focal_length=args.focal_length,
                    )
                    t_ms = (time.time() - t_start) * 1000

                    if rect_a is not None:
                        status = f"IoU={iou:.4f} (essential)"
                    elif iou > 0 and n_inliers == 0:
                        status = f"IoU={iou:.4f} (homography, skipped)"
                    else:
                        status = "FAILED"
                    print(
                        f"[{pair_idx + 1:>3d}] "
                        f"{prev_label:20s} <-> {label:20s} | "
                        f"{status} | {n_inliers:4d} inliers | {t_ms:6.0f}ms"
                    )

                    if plots_dir and rect_a is not None and rect_b is not None:
                        assert prev_label is not None
                        plot_essential_pair(
                            prev_label,
                            label,
                            prev_frame,
                            frame,
                            rect_a,
                            rect_b,
                            iou,
                            n_inliers,
                            t_ms,
                            str(plots_dir / f"{prev_label}<->{label}.jpg"),
                        )

                    results.append(
                        {
                            "pair": f"{prev_label} <-> {label}",
                            "iou": float(iou),
                            "n_inliers": int(n_inliers),
                            "t_ms": float(t_ms),
                            "skipped": bool(
                                iou > 0 and n_inliers == 0 and rect_a is None
                            ),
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

    if args.output_dir:
        out_dir = Path(args.output_dir)
        save_results(results, out_dir)
    if plots_dir:
        print(f"\nPlots: {plots_dir}")


if __name__ == "__main__":
    main()
