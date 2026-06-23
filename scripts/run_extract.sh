#!/bin/bash

# Usage: run_extract.sh <video_dir> [prefix] [suffix] [output_dir]
#   video_dir  - Directory containing video files (required)
#   prefix     - Filename prefix filter (default: empty = all files)
#   suffix     - Filename suffix/extension (default: MP4)
#   output_dir - Output base directory (default: extracted)

if [ $# -lt 1 ]; then
    echo "Error: video_dir is required" >&2
    echo "Usage: $0 <video_dir> [prefix] [suffix] [output_dir]" >&2
    echo "  prefix defaults to '' (all files)" >&2
    echo "  suffix defaults to 'MP4'" >&2
    echo "  output_dir defaults to 'extracted'" >&2
    exit 1
fi

VIDEO_DIR="$1"
PREFIX="${2:-}"
SUFFIX="${3:-MP4}"
OUTPUT_BASE="${4:-extracted}"

if [ ! -d "$VIDEO_DIR" ]; then
    echo "Error: directory not found: $VIDEO_DIR" >&2
    exit 1
fi

# Build the glob pattern
PATTERN="${VIDEO_DIR}/${PREFIX}*.${SUFFIX}"

count=0
for vid in $PATTERN; do
    if [ ! -f "$vid" ]; then
        continue
    fi
    filename=$(basename "$vid" ."$SUFFIX")
    output_dir="${OUTPUT_BASE}/${filename}"

    echo "====================================="
    echo "开始处理：$vid"
    echo "输出目录：$output_dir"
    echo "====================================="

    uv run python -m frame_extractor extract \
        --mode raft \
        --input "$vid" \
        --output "$output_dir" \
        --coarse-step-mode momentum \
        --coarse-step-max 180 \
        --verbose

    echo -e "\n$vid 处理完成\n"
    count=$((count + 1))
done

if [ "$count" -eq 0 ]; then
    echo "Warning: no files matched pattern: $PATTERN" >&2
fi

echo "全部视频处理完毕！共处理 $count 个文件"