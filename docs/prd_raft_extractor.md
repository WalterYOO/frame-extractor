# PRD: RAFT 光流帧提取器

## 1. 概述

### 1.1 产品名称
RAFT 光流帧提取器 (RAFT Optical Flow Frame Extractor)

### 1.2 目标
基于 RAFT (Recurrent All-Pairs Field Transforms) 光流模型，通过光流匹配比例评估视频帧间重叠度，实现智能关键帧提取。

### 1.3 背景
现有帧提取器使用 SIFT 特征点 + 单应性矩阵计算 IoU 来评估帧间重叠度。SIFT 方法在纹理丰富的场景中表现良好，但在低纹理、运动模糊或光照剧烈变化的场景中容易失效。RAFT 光流提供稠密逐像素匹配，能够更鲁棒地估计帧间运动。

## 2. 核心算法

### 2.1 重叠度指标
使用 RAFT 特征点匹配比例 (Match Ratio) 作为帧间重叠度指标：

- 在帧 A 上均匀采样 N 个网格点（默认 2000 个）
- 通过 RAFT 光流场找到每个点在帧 B 中的对应位置
- 有效对应点（落在帧 B 范围内的点数）占比即为匹配比例
- 匹配比例范围 [0, 1]，值越大表示两帧重叠度越高

**为什么使用匹配比例而非 IoU：**
- 单应性矩阵要求场景近似平面或纯旋转，对于存在视差/深度的场景误差大
- 匹配比例直接从光流场计算，不需要估计单应性矩阵
- 计算效率更高（跳过 RANSAC 和多边形 IoU 计算）
- 对非重叠区域的自然惩罚：超出边界的对应点会被自动排除

### 2.2 粗精搜索算法

采用两级搜索策略，在效率和精度之间取得平衡：

#### 粗搜 (Coarse Search)
- **步长**: 用户可配置，默认 60 帧
- 从上一选中帧开始，按粗搜步长向前跳跃探测
- 计算探测帧与上一选中帧之间的重叠度
  - 若重叠度落在 [下限, 上限] 内 → 接受该帧，设为新的选中帧
  - 若重叠度 > 上限 → 帧间太过相似，继续向前粗搜
  - 若重叠度 < 下限 → 帧间差异太大，触发精搜

#### 精搜 (Fine Search)
- **步长**: 用户可配置，默认 10 帧
- 在粗搜的「前一探测帧」到「当前探测帧」范围内进行精细扫描
- 以精搜步长逐一计算每个候选帧与上一选中帧的重叠度
- 选择重叠度最接近期望值的帧作为结果

#### 算法流程

```
帧 0 → 选中（第一帧）

循环:
  ▸ 粗搜:
    probe = last_frame + coarse_step
    计算 overlap(last, probe)
    
    case overlap ∈ [lower, upper]:
      → 接受 probe，last = probe，继续粗搜
    
    case overlap > upper:
      → 帧间太相似，probe += coarse_step，继续粗搜
    
    case overlap < upper:
      → 触底，启动精搜
    
  ▸ 精搜:
    for f = prev_probe → probe 以 fine_step 步进:
      计算 overlap(last, f)
    选择 overlap 最接近 expected 的帧
    → 接受，last = 选中帧，回到粗搜
  ▸ 若 probe ≥ 总帧数 → 结束
```

### 2.3 搜索参数

| 参数 | 说明 | 默认值 | 范围 |
|------|------|--------|------|
| coarse_step | 粗搜步长（帧数） | 60 | [1, ∞) |
| fine_step | 精搜步长（帧数） | 10 | [1, coarse_step) |
| expected_overlap | 期望重叠度 | 0.80 | [0, 1] |
| overlap_upper | 重叠度上限 | 0.85 | [expected, 1] |
| overlap_lower | 重叠度下限 | 0.75 | [0, expected] |
| coarse_step_weight | 旧步长权重 (WMA) | 0.9 | (0, 1] |
| coarse_step_momentum | 动量系数 (Momentum) | 0.9 | (0, 1) |
| coarse_step_mode | 粗搜步长更新模式 | wma | fixed / wma / momentum |
| coarse_step_max | 粗搜步长上限 | None | [coarse_step, ∞) 或 None |

### 2.4 动态粗搜步长

每次选中帧后，根据 `coarse_step_mode` 参数选择三种更新模式之一：

**fixed（固定步长）**
步长始终保持初始值 `coarse_step`，不更新。

**wma（加权移动平均）**
```
new_step = old_weight × coarse_step + (1 - old_weight) × actual_spacing
coarse_step = max(new_step, 1)
```
步长平滑地向实际间距靠近，旧权重越大自适应越慢。

**momentum（动量移动平均）**
```
delta = actual_spacing - coarse_step
velocity = momentum × velocity + (1 - momentum) × delta
coarse_step = max(coarse_step + velocity, 1)
```
引入动量项累积间距变化趋势。当间距持续大于步长时产生正向加速，步长更快追上视频速度；间距振荡时动量项起平滑作用。

## 3. 架构设计

### 3.1 模块划分

```
src/frame_extractor/
├── overlap/
│   ├── __init__.py      # 导出 RAFTOverlapCalculator
│   ├── base.py          # OverlapCalculator 协议接口
│   ├── raft.py          ★ RAFT 光流重叠度计算器（新增）
│   └── sift.py          # SIFT 重叠度计算器（已有）
├── modes/
│   ├── __init__.py
│   ├── base.py          # ExtractionMode 抽象基类
│   ├── raft_overlap.py  ★ RAFT 粗精搜提取模式（新增）
│   └── overlap.py       # SIFT 重叠提取模式（已有）
├── extractor.py         # FrameExtractor 编排器
└── cli.py               # 命令行入口
```

### 3.2 RAFTOverlapCalculator

类名: `RAFTOverlapCalculator`

**初始化:**
- 加载 torchvision RAFT-Large 预训练模型
- 自动检测设备 (CUDA → MPS → CPU)
- 可选配置：图像缩放尺寸 (max_size)、采样点数 (n_samples)

**核心方法:**
- `compute_overlap(frame_a, frame_b)` → float: 计算两帧的匹配比例
- 内部使用 PyTorch 推理 + 缓存机制避免重复加载模型

### 3.3 RaftOverlapMode

类名: `RaftOverlapMode`

**参数:**
- `coarse_step`: 粗搜步长（默认 60）
- `fine_step`: 精搜步长（默认 10）
- `expected_overlap`: 期望重叠度（默认 0.80）
- `overlap_upper`: 重叠度上限（默认 0.85）
- `overlap_lower`: 重叠度下限（默认 0.75）

**输出:**
- 帧文件：`frame_00001.png` / `frame_00002.png` ...
- `metadata.json`: 每帧的索引、时间戳、重叠度
- `report.json`: 提取统计报告

## 4. 性能和资源要求

### 4.1 硬件要求
- **推荐**: NVIDIA GPU (CUDA) 或 Apple Silicon (MPS)
- **最低**: CPU（速度约为 GPU 的 1/10）
- **显存**: ≥ 2GB（RAFT-Large 模型约 500MB）

### 4.2 性能目标
- GPU (RTX 3060): < 200ms/对（640p 图像）
- CPU (M3 Max): < 500ms/对（640p 图像）
- 内存: < 2GB 峰值

## 5. 使用方式

### 5.1 CLI 示例

```bash
# 基本使用
uv run frame_extractor extract \
  --input video.mp4 \
  --output output_dir \
  --mode raft \
  --coarse-step 60 \
  --fine-step 10 \
  --expected-overlap 0.80 \
  --overlap-lower 0.75 \
  --overlap-upper 0.85

# 密集提取（小步长）
uv run frame_extractor extract \
  --input video.mp4 \
  --output output_dir \
  --mode raft \
  --coarse-step 30 \
  --fine-step 5 \
  --expected-overlap 0.75 \
  --overlap-lower 0.65 \
  --overlap-upper 0.85
```

## 6. 验收标准

1. RAFT 模型在首次调用时正常加载，自动选择最佳设备
2. match_ratio 正确反映帧间重叠度（完全相同的两帧 → 1.0，完全不同的两帧 → 0.0）
3. 粗搜步进逻辑正确：重叠度过高时继续前进，落入区间时接受
4. 精搜触发正确：当粗搜前后帧跨越上下界时启动精搜
5. 精搜在候选帧中找到最接近期望值的帧
6. CLI 参数均可从命令行配置
7. 边角情况处理：视频末尾正确处理、空视频报错、极短视频的边界处理