# PRD: 帧提取器 (Frame Extractor)

## 1. 产品概述

从输入视频中提取适合三维重建的高质量帧集合，确保帧间具有足够的几何重叠度，同时规避模糊帧，为下游 SfM/MVS 管线（如 OpenMVS、Colmap）提供最优输入。

### 1.1 目标场景

- 数字孪生：实体场景扫描后的视频转重建数据集
- 文物的环拍视频提取
- 无人机巡检视频提取

### 1.2 成功标准

| 指标 | 目标值 |
|------|--------|
| 模糊帧混入率 | < 5%（输出的帧中 BRISQUE 评分超过阈值的比例） |
| 帧间最佳 IoU | 目标值 0.65，容差 ±0.1 |
| 单帧处理耗时 | <= 2 秒（1080p，指被选中输出的帧的平均摊销耗时，含 SIFT + BRISQUE） |
| 支持视频格式 | MP4 / MOV / AVI / MKV |

---

## 2. 提取模式

### 2.1 定时提取 (Timed Mode)

按固定的时间间隔（或帧间隔）抽取候选帧，然后对每一帧做清晰度检测与偏移修正。帧提取直接调用 ffmpeg 命令，避免逐帧解码的开销。

**参数**:

```
--mode timed
--interval <seconds>        时间间隔，默认 2.0s
--interval-frames <int>     或按帧间隔，默认 60（与 interval 二选一）
```

**流程**:

```
# 1. 计算所有提取时间点
timestamps = [0, interval, 2*interval, ...]

# 2. 直接调用 ffmpeg 按时间点提取帧（一次性完成）
# ffmpeg -i video.mp4 -vf "select='eq(n\,0)+eq(n\,60)+...'" -vsync vfr frame_%05d.png
# 或分次调用 ffmpeg -ss <t> -i video.mp4 -frames:v 1 out.png

# 3. 对每张提取的帧做清晰度校验与偏移修正
for frame in extracted_frames:
    sharp_frame = adjust_for_sharpness(frame, video_reader, window=±N frames)
    output(sharp_frame)
```

**说明**: 定时模式下 ffmpeg 可以直接 seek 到指定时间戳并输出单帧，无需 Python 逐帧遍历。对于偏移修正需要的相邻帧，通过 cv2.VideoCapture 局部读取即可。

### 2.2 重叠度提取 (Overlap Mode)

以帧间重叠 IoU 的**目标值**为中心，在容差范围内择优选择帧：太近说明帧间隔太少，太远说明交叉内容不足。最终选出的帧需同时满足：IoU 最接近目标值，且 BRISQUE 评分通过清晰度要求。

视频解码通过 ffmpeg 后端实现（`cv2.CAP_FFMPEG`），并采用动态 seek 步长优化：初始步长由用户指定，后续根据实际落入容差窗口的帧间距做移动平均来调整，减少不必要的逐帧解码。

**参数**:

```
--mode overlap
--target-iou <float>        目标重叠 IoU，默认 0.65
--iou-tolerance <float>     IoU 容差，默认 0.1（即接受 0.55 ~ 0.75）
--initial-seek-step <int>   初始 seek 步长（帧数），默认 30
--max-frames <int>          最大输出帧数（早停），默认无限制
```

**流程**:

```
video = cv2.VideoCapture(input_path)          # ffmpeg 后端
last_selected = extract_first_sharp_frame(video)
seek_step = initial_seek_step
frame_spacing_history = deque(maxlen=10)       # 移动平均窗口

for _ in range(video):
    # 1. 以 seek_step 为步长跳跃 seek，快速定位到容差窗口附近
    current_pos = video.get(cv2.CAP_PROP_POS_FRAMES)
    video.set(cv2.CAP_PROP_POS_FRAMES, current_pos + seek_step)
    candidate = video.read()

    iou = compute_iou(last_selected, candidate)

    # 2. 如果 overshoot（超出容差下限），回退并逐帧精细扫描
    if iou < target_iou - tolerance:
        video.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
        # 从 seek 起点逐帧扫描容差窗口
        candidates = []
        while True:
            f = video.read()
            iou_f = compute_iou(last_selected, f)
            if iou_f < target_iou - tolerance:
                break
            candidates.append((f, iou_f))
    else:
        # 已在窗口内或以上，向前后扩展收集完整窗口
        candidates = collect_window_around(candidate, last_selected, video)

    # 3. 在窗口内选最接近目标 IoU 的候选
    candidates.sort(key=lambda c: abs(c[1] - target_iou))
    best_candidate, best_iou = candidates[0]

    # 4. 清晰度校验与偏移修正
    sharp_frame = adjust_for_sharpness(best_candidate, video, window=±N frames)
    if sharp_frame is None:
        log.warning("all frames in window are blurry, skipping")
        continue

    # 5. 更新动态 seek 步长（移动平均）
    actual_spacing = sharp_frame.idx - last_selected.idx
    frame_spacing_history.append(actual_spacing)
    seek_step = int(sum(frame_spacing_history) / len(frame_spacing_history))
    seek_step = max(seek_step, 1)

    output(sharp_frame)
    last_selected = sharp_frame
```

**说明**: 随着两帧距离增加，IoU 单调下降。算法沿视频顺序收集所有落入容差窗口的候选帧，从中选出 IoU 最接近目标值的那一帧，再对其做清晰度校验。若该帧模糊，则在前后窗口内搜索更清晰的替代帧。若视频末尾 IoU 始终未达到窗口下限，则停止提取。但若视频结束时最后一帧候选与上一帧的 IoU 仍在容差范围内，则强制输出最后一帧以确保覆盖视频尾部，避免 3D 重建区域不完整。

**动态 Seek 步长说明**: 相邻两帧被选中后，记录实际帧间距。以最近 N 次的移动平均作为下一次 seek 的步长。如果视频某段场景变化快（帧间距小），步长自动缩短；场景变化慢（帧间距大），步长自动拉大，减少不必要的解码和 SIFT 计算。

---

## 3. 清晰度检测与偏移修正

### 3.1 BRISQUE 无参考画质评估

- **算法**: BRISQUE (Blind/Referenceless Image Quality Evaluation)
- **Python 实现**: `brisque` 独立 Python 包（基于预训练回归模型）
- **评分范围**: 约 0-100，**越低越好**
  - ＜20：清晰（几乎无运动模糊）
  - 20～40：轻微运动模糊
  - ＞40：明显重度运动模糊（拖影严重）

### 3.2 偏移修正策略

当候选帧 BRISQUE 评分超过模糊阈值时，在前后窗口内搜索最清晰的帧：

```
def adjust_for_sharpness(center_frame, window=15):
    best_score = infinity
    best_frame = center_frame
    for offset in range(-window, window+1):
        f = center_frame + offset
        if f out of range: continue
        score = brisque(f)
        if score < best_score:
            best_score = score
            best_frame = f
    # 如果最佳帧改善不够显著，仍使用中心帧
    if best_score < score(center) - delta:
        return best_frame
    return center_frame
```

**参数**:

```
--sharpness-threshold <float>   BRISQUE阈值，默认 20.0
--sharpness-window <int>        前后搜索窗口大小，默认 15 帧
--sharpness-delta <float>       最小改善阈值，默认 5.0
```

### 3.3 边界情况

| 情况 | 处理 |
|------|------|
| 整段窗口都模糊（运动模糊段） | 标记为 skip，日志警告，跳过该区域 |
| 窗口内清晰度差异 < delta | 保留原始候选帧 |
| 偏移后与下一帧 IoU 超出容差范围 | 重叠度模式下重新校验，必要时继续后移 |

---

## 4. 重叠度计算

### 4.1 主方案: SIFT + IoU

**原理**: 对两张帧分别提取 SIFT 特征点，通过 FLANN 匹配，将匹配点在图像平面上的覆盖区域投影，计算重叠 IoU。

**具体步骤**:

1. 对帧 A、帧 B 分别提取 SIFT 关键点 + 描述子
2. FLANN Based Matcher 做双向匹配（ratio test < 0.75）
3. 将匹配关键点在 A、B 上的坐标分别做凸包或密度估计
4. IoU = Area(match_A ∩ match_B) / Area(match_A ∪ match_B)

**基于变换矩阵的 IoU 计算**:

利用匹配点估计两帧间的透视变换矩阵，然后计算重叠 IoU：

```
# 1. 用 RANSAC 估计透视变换矩阵 H
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC)

# 2. 将帧 A 的四个角点和帧 B 的四个角点经 H 变换到同一坐标系
# 3. 计算两个四边形之间的重叠 IoU
iou = polygon_iou(warp_A, warp_B)
```

若场景基本为平面或相机以平移为主，也可用仿射变换（`cv2.estimateAffine2D`）代替透视变换，计算量更小。

**性能考量**: 变换矩阵只需四个角点变换和凸多边形 IoU 计算，开销极小，瓶颈主要在 SIFT 特征提取环节。

**实现**: `cv2.SIFT_create()` + `cv2.FlannBasedMatcher`

### 4.2 备选方案: RAFT 光流

如果 SIFT 在以下场景中效果不佳，切换到 RAFT：

- 纹理缺失区域（白墙、水面）
- 剧烈光照变化
- 高速运动导致的特征断裂

**切换原则**:

- Phase 1: 先用 SIFT 完成 MVP，在 3-5 组真实视频上做验证
- Phase 2 条件触发: 如果 SIFT IoU 误判率 > 15% 或用户反馈重叠度不准确，引入 RAFT
- RAFT 通过双向光流计算重叠区域：对每一帧计算前向/后向光流，重叠区域 = 光流覆盖一致的区域

### 4.3 性能优化

| 优化点 | 方案 |
|--------|------|
| SIFT 重复计算 | 对已输出的帧缓存描述子，不重复提取 |
| 大分辨率视频 | 缩放到 960px 宽后再做 SIFT（保持比例） |
| 并行 | 相邻帧的 BRISQUE 评估可并行（SIFT 有依赖顺序） |

---

## 5. 接口设计

### 5.1 CLI 入口

```bash
python -m frame_extractor extract \
    --input video.mp4 \
    --output ./frames/ \
    --mode overlap \
    --target-iou 0.65 \
    --iou-tolerance 0.1 \
    --sharpness-threshold 20.0 \
    --sharpness-window 15 \
    --format png \
    --max-frames 200
```

### 5.2 Python API

```python
from frame_extractor import FrameExtractor

extractor = FrameExtractor(
    mode="overlap",
    target_iou=0.65,
    iou_tolerance=0.1,
    sharpness_threshold=20.0,
    sharpness_window=15,
)

frames = extractor.extract(
    input_path="video.mp4",
    output_dir="./frames/",
    format="png",
    max_frames=200,
)
# frames: list[ExtractedFrame]
#   .path, .timestamp, .brisque_score, .overlap_with_prev
```

### 5.3 输出格式

```
./frames/
├── frame_00001.png        # 提取的图片
├── frame_00002.png
├── ...
├── metadata.json          # 帧级元数据
└── report.json            # 提取报告
```

**metadata.json**:

```json
[
  {
    "filename": "frame_00001.png",
    "timestamp_sec": 0.042,
    "original_frame_idx": 1,
    "brisque_score": 18.3,
    "offset_from_candidate": 0,
    "iou_with_prev": null
  },
  {
    "filename": "frame_00002.png",
    "timestamp_sec": 2.083,
    "original_frame_idx": 62,
    "brisque_score": 22.1,
    "offset_from_candidate": 3,
    "iou_with_prev": 0.68
  }
]
```

**report.json**:

```json
{
  "input": "video.mp4",
  "resolution": "1920x1080",
  "duration_sec": 45.2,
  "total_frames_scanned": 1356,
  "total_frames_extracted": 87,
  "mode": "overlap",
  "sharpness_skipped": 3,
  "average_brisque": 21.4,
  "overlap_method": "sift",
  "processing_time_sec": 243.1
}
```

---

## 6. 技术选型

| 模块 | 选择 | 理由 |
|------|------|------|
| 视频读取 | OpenCV (`cv2.VideoCapture`) | 轻量、跨平台 |
| SIFT 特征 | OpenCV `cv2.SIFT_create()` | GPL 已放开专利，成熟稳定 |
| 特征匹配 | OpenCV `FlannBasedMatcher` | 比 BF 匹配快一个数量级 |
| BRISQUE | `brisque` | 独立 Python 包，预训练模型即拿即用 |
| RAFT（备选） | `raft` + 官方预训练权重 | 光流 SOTA，MAE 最低 |
| CLI 框架 | `argparse` 或 `typer` | 轻量、类型安全 |
| 依赖管理 | `uv` | 项目已配置 |

---

## 7. 项目结构

```
frame_extractor/
├── src/frame_extractor/
│   ├── __init__.py
│   ├── cli.py                  # CLI 入口
│   ├── extractor.py            # 主提取器
│   ├── modes/
│   │   ├── __init__.py
│   │   ├── base.py             # 提取模式接口
│   │   ├── timed.py            # 定时模式
│   │   └── overlap.py          # 重叠度模式
│   ├── quality/
│   │   ├── __init__.py
│   │   └── brisque.py          # 清晰度评估
│   ├── overlap/
│   │   ├── __init__.py
│   │   ├── base.py             # 重叠度计算接口
│   │   ├── sift.py             # SIFT 实现
│   │   └── raft.py             # RAFT 实现（Phase 2）
│   └── video.py                # 视频读取工具
├── tests/
│   ├── test_extractor.py
│   ├── test_brisque.py
│   ├── test_sift_overlap.py
│   └── fixtures/               # 测试视频片段
└── samples/                    # 示例输出
```

---

## 8. 实施计划

### Phase 1 — MVP (1-2 周)

- [ ] 定时提取模式 + BRISQUE 偏移修正
- [ ] SIFT 重叠度计算 + 重叠度提取模式
- [ ] CLI 基本入口
- [ ] metadata.json 输出
- [ ] 基础单元测试

### Phase 2 — 验证与优化 (1 周)

- [ ] 真实视频数据集验证（3-5 组场景视频）
- [ ] SIFT vs RAFT 对比实验（如 SIFT 效果不佳）
- [ ] 性能基准测试与优化
- [ ] report.json 统计报告

### Phase 3 — 打磨 (视情况)

- [ ] RAFT 光流备选实现（若 Phase 2 验证触发 SIFT 不足的条件）
- [ ] GPU 加速（CUDA SIFT / RAFT）
- [ ] 批量视频处理
- [ ] 进度条与日志

---

## 9. 风险与缓解

| 风险 | 影响 | 缓解 |
|------|------|------|
| SIFT 在纹理缺失区域失效 | 重叠度计算偏差 | Phase 2 验证，必要时切换到 RAFT |
| BRISQUE 对某些场景误判（如雾气、低光照） | 跳过好帧 | 允许用户调高阈值或关闭偏移修正 |
| 长视频内存占用 | OOM | 流式读帧，不一次性加载 |
| OpenCV SIFT 在部分 Linux 发行版中缺失 | 无法运行 | 回退到 `skimage.feature.orb` 或 `pycolmap` |
| RAFT 推理慢（~1fps on CPU） | 处理耗时 | 仅在 GPU 环境下启用，MVP 阶段不强制 |

---

## 10. 开放问题

1. **目标 IoU 和容差如何选择？** — 默认 target=0.65 tolerance=0.1，对环拍场景可将 target 降至 0.55
2. **输出帧分辨率是否保持原始？** — 默认保持，可加 `--resize` 选项用于加速
3. **是否需要对视频做关键帧预检测？** — 当前不考虑，依赖 SIFT 重叠度即可区分跳帧场景
4. **360°相机支持？** — Phase 3 视需求评估
