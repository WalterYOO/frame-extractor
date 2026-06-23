"""Benchmark LightGlue vs SIFT on extracted frames for overlap calculation."""

import time
from pathlib import Path

from bench_helpers import (
    get_device,
    lightglue_match,
    load_color,
    load_lightglue,
    plot_pair,
    print_summary,
    save_results,
    sift_match,
)

FRAMES_DIR = "/Users/walter/Documents/数字孪生/frame_extractor/data/taian/frames/DJI_20260207140945_0001_D_60fps_skip_hevc_frames_3"

TEST_PAIRS = [
    ("frame_000001.png", "frame_000002.png"),
    ("frame_000002.png", "frame_000003.png"),
    ("frame_000006.png", "frame_000007.png"),
    ("frame_000011.png", "frame_000012.png"),
    ("frame_000048.png", "frame_000049.png"),
    ("frame_000088.png", "frame_000089.png"),
    ("frame_000113.png", "frame_000114.png"),
    ("frame_000160.png", "frame_000161.png"),
    ("frame_000001.png", "frame_000010.png"),
    ("frame_000001.png", "frame_000050.png"),
]

PLOTS_DIR = Path(__file__).parent / "outputs" / "lightglue_bench"


def main():
    device = get_device()
    print(f"Device: {device}")
    print("=== Loading LightGlue model ===")
    t0 = time.time()
    processor, model = load_lightglue(device)
    print(f"Model loaded in {time.time() - t0:.1f}s\n")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for name_a, name_b in TEST_PAIRS:
        path_a = f"{FRAMES_DIR}/{name_a}"
        path_b = f"{FRAMES_DIR}/{name_b}"

        img_a = load_color(path_a)
        img_b = load_color(path_b)

        # SIFT
        t_sift = time.time()
        iou_sift, pts_a_s, pts_b_s, good_s, H_sift = sift_match(img_a, img_b)
        t_sift_ms = (time.time() - t_sift) * 1000

        # LightGlue
        t_lg = time.time()
        iou_lg, kp0_lg, kp1_lg, H_lg = lightglue_match(
            path_a,
            path_b,
            processor,
            model,
            device,
        )
        t_lg_ms = (time.time() - t_lg) * 1000

        delta = abs(iou_lg - iou_sift)
        print(
            f"{name_a:20s} <-> {name_b:20s} | "
            f"SIFT: IoU={iou_sift:.4f} ({len(good_s):3d} m, {t_sift_ms:5.0f}ms) | "
            f"LG: IoU={iou_lg:.4f} ({len(kp0_lg):3d} m, {t_lg_ms:5.0f}ms) | "
            f"delta={delta:.3f}"
        )

        # Plot ALL pairs
        pair_label = f"{name_a[:-4]}<->{name_b[:-4]}"
        plot_pair(
            name_a,
            name_b,
            img_a,
            img_b,
            iou_lg,
            kp0_lg,
            kp1_lg,
            H_lg,
            iou_sift,
            pts_a_s,
            pts_b_s,
            good_s,
            H_sift,
            str(PLOTS_DIR / f"{pair_label}.jpg"),
        )

        results.append(
            {
                "pair": f"{name_a} <-> {name_b}",
                "iou_sift": iou_sift,
                "iou_lg": iou_lg,
                "delta": iou_lg - iou_sift,
                "matches_lg": len(kp0_lg),
                "matches_sift": len(good_s),
                "t_sift_ms": t_sift_ms,
                "t_lg_ms": t_lg_ms,
            }
        )

    print_summary(results)
    save_results(results, PLOTS_DIR)
    print(f"\nPlots: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
