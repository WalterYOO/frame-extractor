"""CLI entry point for frame extractor."""

import argparse
import logging
import sys
from pathlib import Path

from frame_extractor.extractor import FrameExtractor


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="frame_extractor",
        description="Extract frames from video for 3D reconstruction",
    )
    subparsers = parser.add_subparsers(dest="command")

    extract_p = subparsers.add_parser("extract", help="Extract frames")
    extract_p.add_argument("--input", required=True, help="Input video path")
    extract_p.add_argument("--output", required=True, help="Output directory")
    extract_p.add_argument(
        "--mode",
        choices=["timed", "overlap"],
        default="overlap",
        help="Extraction mode (default: overlap)",
    )
    extract_p.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Time interval in seconds for timed mode",
    )
    extract_p.add_argument(
        "--interval-frames",
        type=int,
        default=None,
        help="Frame interval for timed mode",
    )
    extract_p.add_argument(
        "--target-iou",
        type=float,
        default=0.65,
        help="Target IoU for overlap mode (default: 0.65)",
    )
    extract_p.add_argument(
        "--iou-tolerance",
        type=float,
        default=0.1,
        help="IoU tolerance (default: 0.1)",
    )
    extract_p.add_argument(
        "--initial-seek-step",
        type=int,
        default=30,
        help="Initial seek step in frames (default: 30)",
    )
    extract_p.add_argument(
        "--sharpness-threshold",
        type=float,
        default=40.0,
        help="BRISQUE rejection threshold (default: 40.0)",
    )
    extract_p.add_argument(
        "--format",
        default="png",
        choices=["png", "jpg", "bmp", "tiff"],
        help="Output format (default: png)",
    )
    extract_p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum output frames",
    )
    extract_p.add_argument(
        "--verbose", "-v", action="store_true", help="Verbose logging"
    )
    extract_p.add_argument(
        "--log-file",
        default=None,
        help="Write logs to the specified file in addition to stdout",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    Path(args.output).mkdir(parents=True, exist_ok=True)

    log_file = args.log_file or str(Path(args.output) / "extract.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
    )
    logging.root.addHandler(file_handler)
    logging.info("Log file: %s", log_file)

    extractor = FrameExtractor(
        mode=args.mode,
        target_iou=args.target_iou,
        iou_tolerance=args.iou_tolerance,
        sharpness_threshold=args.sharpness_threshold,
        interval_sec=args.interval,
        interval_frames=args.interval_frames,
        initial_seek_step=args.initial_seek_step,
        max_frames=args.max_frames,
    )

    frames = extractor.extract(
        input_path=args.input,
        output_dir=args.output,
        fmt=args.format,
        max_frames=args.max_frames,
    )

    logging.info("Extracted %d frames", len(frames))
