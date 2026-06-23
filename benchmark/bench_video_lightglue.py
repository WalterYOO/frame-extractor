"""Benchmark LightGlue vs SIFT on adjacent frames streamed from a video (no disk I/O)."""

import argparse
import time
from pathlib import Path

import cv2
from bench_helpers import (
    get_device,
    lightglue_match,
    load_lightglue,
    plot_pair,
    print_summary,
    save_results,
    sift_match,
)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark LightGlue vs SIFT on adjacent video frames (streaming)",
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
    print("=== Loading LightGlue model ===")
    t0 = time.time()
    processor, model = load_lightglue(device)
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
                    iou_sift, pts_a_s, pts_b_s, good_s, H_sift = sift_match(
                        prev_frame, frame
                    )
                    t_sift_ms = (time.time() - t_sift) * 1000

                    # LightGlue
                    t_lg = time.time()
                    iou_lg, kp0_lg, kp1_lg, H_lg = lightglue_match(
                        prev_frame,
                        frame,
                        processor,
                        model,
                        device,
                    )
                    t_lg_ms = (time.time() - t_lg) * 1000

                    delta = abs(iou_lg - iou_sift)
                    print(
                        f"[{pair_idx + 1:>3d}] "
                        f"{prev_label:20s} <-> {label:20s} | "
                        f"SIFT: IoU={iou_sift:.4f} ({len(good_s):3d} m, {t_sift_ms:5.0f}ms) | "
                        f"LG: IoU={iou_lg:.4f} ({len(kp0_lg):3d} m, {t_lg_ms:5.0f}ms) | "
                        f"delta={delta:.3f}"
                    )

                    # Plot
                    if plots_dir and not args.no_plot:
                        plot_pair(
                            prev_label,
                            label,
                            prev_frame,
                            frame,
                            iou_lg,
                            kp0_lg,
                            kp1_lg,
                            H_lg,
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
                            "iou_lg": iou_lg,
                            "delta": iou_lg - iou_sift,
                            "matches_lg": len(kp0_lg),
                            "matches_sift": len(good_s),
                            "t_sift_ms": t_sift_ms,
                            "t_lg_ms": t_lg_ms,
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

    # Save results to JSON
    if args.output_dir:
        save_results(results, Path(args.output_dir))
    if plots_dir:
        print(f"\nPlots: {plots_dir}")


if __name__ == "__main__":
    main()
