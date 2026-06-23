# Frame Extractor

视频帧提取工具，为三维重建（SfM/MVS）提取高质量帧集合。

## 功能

- **定时提取** — 按固定时间或帧间隔提取
- **重叠度提取** — 以 SIFT + 透视变换计算帧间 IoU，按需控制重叠度
- **RAFT 光流提取** — 以 RAFT 光流匹配比例计算帧间重叠度，支持粗/精两级搜索
- **清晰度检测** — OpenCV BRISQUE 评估，自动跳过模糊帧
- **输出格式** — PNG/JPG 帧 + `metadata.json` + `report.json`

## 安装

```bash
uv sync
```

## 使用

```bash
# 定时提取（每秒 1 帧）
uv run python -m frame_extractor extract \
    --input video.mp4 \
    --output ./frames/ \
    --mode timed \
    --interval 1.0

# 重叠度提取（目标 IoU 0.65）
uv run python -m frame_extractor extract \
    --input video.mp4 \
    --output ./frames/ \
    --mode overlap \
    --target-iou 0.65 \
    --max-frames 200

# RAFT 光流提取（期望重叠度 0.80）
uv run python -m frame_extractor extract \
    --input video.mp4 \
    --output ./frames/ \
    --mode raft \
    --coarse-step 60 \
    --fine-step 10 \
    --expected-overlap 0.80 \
    --overlap-lower 0.75 \
    --overlap-upper 0.85 \
    --max-frames 200
```

## Python API

```python
from frame_extractor import FrameExtractor

extractor = FrameExtractor(
    mode="overlap",
    target_iou=0.65,
    sharpness_threshold=40.0,
)

frames = extractor.extract(
    input_path="video.mp4",
    output_dir="./frames/",
    format="png",
)

for f in frames:
    print(f.path, f.timestamp_sec, f.brisque_score)

# RAFT 模式
extractor = FrameExtractor(
    mode="raft",
    coarse_step=60,
    fine_step=10,
    expected_overlap=0.80,
    overlap_lower=0.75,
    overlap_upper=0.85,
    coarse_step_weight=0.9,
)
```

## 输出

```
./frames/
├── frame_00001.png        # 提取的图片
├── frame_00002.png
├── ...
├── metadata.json          # 帧级元数据
└── report.json            # 提取报告
```

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | 必填 | 输入视频路径 |
| `--output` | 必填 | 输出目录 |
| `--mode` | `overlap` | 提取模式：`timed` / `overlap` / `raft` |
| `--interval` | - | 定时模式时间间隔（秒） |
| `--interval-frames` | - | 定时模式帧间隔 |
| `--target-iou` | `0.65` | 目标帧间重叠 IoU |
| `--iou-tolerance` | `0.1` | IoU 容差范围 |
| `--initial-seek-step` | `30` | 初始 seek 步长 |
| `--sharpness-threshold` | `40.0` | BRISQUE 模糊阈值 |
| `--format` | `png` | 输出格式：`png` / `jpg` / `bmp` / `tiff` |
| `--max-frames` | - | 最大输出帧数 |
| `--coarse-step` | `60` | RAFT 粗搜步长（帧数） |
| `--fine-step` | `10` | RAFT 精搜步长（帧数） |
| `--expected-overlap` | `0.80` | RAFT 期望重叠度 |
| `--overlap-lower` | `0.75` | RAFT 重叠度下界 |
| `--overlap-upper` | `0.85` | RAFT 重叠度上界 |
| `--coarse-step-weight` | `0.9` | RAFT 粗搜步长旧值权重（WMA 模式） |
| `--coarse-step-momentum` | `0.9` | RAFT 动量系数（Momentum 模式） |
| `--coarse-step-mode` | `wma` | RAFT 粗搜步长模式：fixed / wma / momentum |
| `--coarse-step-max` | - | RAFT 粗搜步长上限（默认无上限） |
| `--verbose` | - | 详细日志 |

## 清晰度评分

BRISQUE 评分范围（越低越清晰）：

| 范围 | 质量 |
|------|------|
| < 20 | 清晰 |
| 20-40 | 轻微模糊 |
| > 40 | 重度模糊 |
