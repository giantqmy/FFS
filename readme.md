# Fast-FoundationStereo（RGB/NIR 深度微调版）

这是 Fast-FoundationStereo（FFS）项目及本仓库 RGB/NIR、偏振输入微调实验的使用说明。上游论文、预训练模型和常规推理功能请参考 [上游项目](https://github.com/NVlabs/Fast-FoundationStereo)；本仓库额外提供的数据读取、伪视差监督、稀疏 LiDAR 监督和偏振融合训练代码。

仓库将训练配置集中在 [`configs/train.yaml`](configs/train.yaml)，统一通过 `scripts/train.py` 启动。过去每种参数组合单独维护的训练包装器已经移除；底层训练器仍保留，按监督和数据流程划分，而不是按实验参数复制代码。

## 1. 环境准备

建议使用项目原有的 Docker 环境，或 Python 3.12、PyTorch 2.6 与 CUDA 12.4：

```bash
conda create -n ffs python=3.12
conda activate ffs
pip install torch==2.6.0 torchvision==0.21.0 xformers --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

请先下载 FFS 研究权重，默认配置引用：

```text
weights/23-36-37/model_best_bp2_serialize.pth
```

数据、标定文件、伪标签和权重都由配置指定；不需要使用者修改训练器源码。所有相对路径均相对于启动命令所在的当前目录，建议在仓库根目录运行命令。

## 2. 统一启动方式

先查看全部参数与可用配置：

```bash
python scripts/train.py --help
```

指定配置文件和 profile 启动：

```bash
python scripts/train.py --config configs/train.yaml --profile pseudo
```

建议先复制模板，创建个人配置，避免直接改动仓库内的默认模板：

```bash
cp configs/train.yaml configs/train.local.yaml
```

在 `configs/train.local.yaml` 里选择一个 profile，修改其中的数据目录、标定文件、预训练模型、GPU 编号、训练轮数和输出目录，再运行：

```bash
python scripts/train.py --config configs/train.local.yaml --profile dolp-input-pim
```

CLI 参数会覆盖 YAML 中的同名配置，适合临时改少量选项：

```bash
python scripts/train.py --config configs/train.local.yaml --profile pseudo --epochs 2 --check-data-only
```

布尔型配置如果在 YAML 中为 `true`，可用 `--no-参数名` 临时关闭，例如：

```bash
python scripts/train.py --config configs/train.local.yaml --profile dolp-input-pim-zero --no-zero-dolp
```

参数名使用训练器原有的命令行格式，例如 YAML `crop_size: [384, 512]` 对应命令行 `--crop-size 384 512`。配置中 `trainer` 用来选取训练流程，不需要手工填写命令行。

## 3. 选择训练配置

模板包含以下预设。运行时的必需路径都应按自己的数据实际位置修改；以 `/path/to/...` 开头的值是占位路径。

| Profile | 训练内容 | 关键差异 |
|---|---|---|
| `depth-dense` | RGB/NIR 稠密深度监督 | 使用 `_depth_dense_u16.png` 深度图 |
| `depth-sparse` | RGB/NIR 稀疏深度监督 | `sparse_depth: true`，只在非零深度位置计算监督 |
| `pseudo` | RGB/NIR 伪视差监督 | 可选独立 RGB/NIR 编码器、随机裁剪和 LiDAR 视差辅助监督 |
| `dolp-pim` | 基础 DoLP-PIM 伪视差训练 | `train_pim_only: true` 时冻结 FFS 主干、只训练融合模块 |
| `dolp-architecture` | 通用 DoLP/偏振架构训练 | 通过 `architecture` 选择架构，并可组合裁剪与 LiDAR 损失 |
| `dolp-input-fusion` | 浅层 DoLP 图像级融合 | 独立 RGB/NIR 编码器、同步随机裁剪 |
| `dolp-input-pim` | 浅层 DoLP-PIM 输入融合 | 真实 DoLP 输入、独立编码器、默认 384×512 裁剪 |
| `dolp-input-pim-zero` | 零 DoLP 对照实验 | `zero_dolp: true`，其他网络设置与 PIM 相同 |
| `dolp-input-pim-lidar` | DoLP-PIM 加 LiDAR 视差监督 | 真实 DoLP，LiDAR 点处以可靠 LiDAR 视差替代伪标签监督 |
| `dolp-input-pim-zero-lidar` | 零 DoLP 加 LiDAR 视差监督 | 零 DoLP 对照，启用同类 LiDAR 视差损失 |
| `dolp-input-pim-local-depth` | PIM 加邻域 LiDAR 深度损失 | 零 DoLP；原伪视差损失之外增加局部 metric-depth L1 |
| `dolp-input-pim-zero-local-depth` | 零 DoLP 局部深度实验 | `lidar_loss_type: local-depth`，默认权重 0.02、半径 5 |
| `rgb-nir-lidar-disparity` | RGB/NIR 伪视差与 LiDAR 视差联合监督 | 不使用偏振输入；LiDAR 点替代伪标签监督 |
| `rgb-nir-shared-lidar-iter8` | RGB/NIR 光强、共享编码器、LiDAR＋伪视差监督 | 无 DoLP 融合；训练和验证均迭代 8 次，训练 20 个 epoch |
| `dolp-pim-only` | 只训练 DoLP-PIM 模块 | 冻结基础 FFS 参数 |

`dolp-architecture` 支持：

- `single-scale`：单尺度 DoLP PIM。
- `multiscale`、`multiscale-identity`、`multiscale-unit-range`：多尺度融合变体。
- `polar`：DoLP 与 AoLP 联合输入，需要提供 RGB/NIR AoLP 目录。
- `dual-cost`：强度和偏振分开的代价体，也需要 AoLP 目录。
- `input-fusion`：浅层卷积输入融合。
- `input-pim`：浅层小波 PIM 输入融合。

每个 profile 都只是统一训练器的参数集合。可以在其基础上修改 `architecture`、`zero_dolp`、`separate_encoders`、`random_crop`、`crop_size`、`lidar_loss_weight` 等字段，不必再新建训练 Python 文件。需要长期复用的实验可以在 `profiles` 下复制一份配置并起一个易懂的名字。

## 4. 数据与标定要求

### RGB/NIR 和标定

RGB 文件按 `_S0_rgb.png` 后缀索引，NIR 文件按 `_S0_nir.png` 索引；文件名前缀必须对应相同的时间戳键。读取后根据标定文件进行双目矫正，因此输入可以是已去畸变图像或按训练器约定的原始图像，务必保证标定与数据相符。

标定文件默认是 `demo_data/rgb_nir_stereo_calibration.json`，其图像尺寸、左右内参、畸变、相对旋转平移用于矫正和深度/视差转换。RGB、NIR、标签尺寸必须与标定尺寸相符。

### 深度监督

深度训练读取 16-bit PNG，按米×256 编码转换为米。默认稠密文件后缀为 `_depth_dense_u16.png`；稀疏深度配置会索引目录里的稀疏深度 PNG，非零点参与监督。也可以用 `depth_suffix` 显式指定标签后缀。

若希望仅用独立稀疏 LiDAR 做验证指标，可设置 `sparse_gt_dir`；启用 `sparse_lidar_validation` 时，验证标签必须与训练标签来源隔离。配置中的 `sparse_gt_suffix` 默认是 `_depth_gt_sparse_u16.png`。

### 伪视差监督

`pseudo_root` 目录结构必须为：

```text
pseudo_labels/
├── metadata.json
├── disparity_left_npy/
│   └── <时间戳>_disp_left_px.npy
└── valid_mask/
    └── <时间戳>_valid_mask.png
```

视差数组必须是在左图矫正网格上的像素视差，掩码与视差尺寸一致。`metadata.json` 需包含矫正几何信息；程序会核验它与相机标定的一致性。伪标签不应再次矫正。伪视差训练配置还需要 `sparse_gt_dir`，用于独立验证或可选的训练 LiDAR 监督；开启 LiDAR loss 时，训练/验证样本按 split 隔离。

### DoLP/AoLP

DoLP 文件名需与 RGB/NIR 时间戳匹配。基础 PIM 数据集约定 RGB DoLP 后缀 `_dolp_rgb.png` 或 `_dolp_color_rgb.png`，NIR DoLP 后缀 `_dolp_nir.png`。通用架构训练会从数据目录中匹配对应 DoLP 图像。`polar` 和 `dual-cost` 还要求 `rgb_aolp_dir`、`nir_aolp_dir` 并采用对应 `_aolp_rgb.png`、`_aolp_nir.png` 后缀。

## 5. 常用配置示例

### 共享编码器、8 次迭代训练

此 profile 已填写原训练服务器的 `bevneed/RGBS0`、`bevneed/NIRS0`、`bevneed/FFS_pseudo_gt` 和 `bevneed/raw_left_sparse_depth_u16` 路径，可直接运行；迁移数据后修改此 profile 中的四个路径：

```bash
python scripts/train.py --profile rgb-nir-shared-lidar-iter8
```

`valid_iters: 8` 控制每次前向传播的视差更新次数，训练和验证均生效；`epochs: 20` 控制训练轮数。该配置不读取 DoLP，也不创建融合模块。

### PIM 随机裁剪微调

修改 `dolp-input-pim` 中的路径后：

```bash
python scripts/train.py --config configs/train.local.yaml --profile dolp-input-pim --check-data-only
python scripts/train.py --config configs/train.local.yaml --profile dolp-input-pim
```

### 训练时使用 LiDAR 视差损失

对通用 DoLP 架构，可复制 `dolp-architecture` profile 并设置：

```yaml
architecture: input-pim
separate_encoders: true
random_crop: true
crop_size: [384, 512]
lidar_loss_weight: 1.0
lidar_loss_type: disparity
```

LiDAR 深度先矫正到左相机网格，再转换成视差。`disparity` 类型在 LiDAR 有效点处使用 LiDAR 目标并从伪标签有效掩码中排除重叠点。设 `lidar_loss_weight: 0` 则关闭训练 LiDAR 项。

### 加入局部 metric-depth 监督

```yaml
architecture: input-pim
lidar_loss_type: local-depth
lidar_loss_weight: 0.02
lidar_radius: 5
lidar_min_disp: 0.1
```

半径 5 对应 11×11 的邻域窗口。该损失与原伪视差项相加，不会删除重叠位置的伪标签损失。邻域可能跨越物体边界，请根据任务选择适当半径和权重。

### 使用 AoLP 输入

选择 `architecture: polar` 或 `dual-cost`，并在配置中增加：

```yaml
rgb_aolp_dir: /data/RGB_AOLP
nir_aolp_dir: /data/NIR_AOLP
```

## 6. 训练、续训与输出

训练开始前建议加 `--check-data-only`。程序会检查可匹配样本、标定几何、训练/验证拆分和有效监督像素；出现路径、尺寸或时间戳不匹配时，应先修正数据或配置。

默认训练输出包括：

- `best_model.pt`：根据对应训练器的验证目标选出的最佳模型。
- `latest.pt`：最近一次训练检查点，可用于续训。
- `config.yaml`：本次训练参数记录。
- `train.txt`、`val.txt`：固定训练/验证样本清单。
- `history.json`：每个 epoch 的训练损失和验证指标。

续训时使用同一训练器和相同目标配置，设置 YAML `resume` 字段或在命令行加 `--resume`：

```bash
python scripts/train.py --config configs/train.local.yaml --profile dolp-input-pim --resume runs/dolp-input-pim/latest.pt --epochs 30
```

对于需要严格对照的多组实验，可把后续配置的 `baseline_run` 指向基准实验输出目录，以复用其 `train.txt` 和 `val.txt` 拆分。续训检查点必须与当前架构、DoLP 模式和 LiDAR loss 设置兼容；损失目标不一致时不要复用检查点。

## 7. 主要命令行参数

参数按训练器能力不同而异，可用 `python scripts/train.py --config ... --profile ... --help`（或查看对应底层脚本的帮助）确认完整选项。常用配置项如下：

| 参数 | 作用 |
|---|---|
| `rgb_dir`、`nir_dir` | RGB/NIR 图像目录 |
| `depth_dir` | 深度监督标签目录 |
| `pseudo_root` | 伪视差与有效掩码根目录 |
| `rgb_dolp_dir`、`nir_dolp_dir` | 偏振 DoLP 图像目录 |
| `rgb_aolp_dir`、`nir_aolp_dir` | AoLP 图像目录，仅偏振架构需要 |
| `sparse_gt_dir` | 稀疏 LiDAR 深度目录，训练或验证时使用 |
| `calibration_file` | 双目标定 JSON |
| `model` | 初始化的 FFS 权重 |
| `output`、`resume` | 输出目录与续训检查点 |
| `epochs`、`batch_size`、`workers`、`lr` | 训练轮数、批量大小、数据线程和学习率 |
| `architecture` | 通用偏振训练器使用的架构变体 |
| `separate_encoders` | 为 RGB 与 NIR 使用独立强度编码器 |
| `random_crop`、`crop_size` | 对训练图像、偏振输入和标签同步随机裁剪；验证保持整帧 |
| `lidar_loss_weight`、`lidar_loss_type` | LiDAR 损失系数及 `disparity`/`local-depth` 类型 |
| `baseline_run` | 复用另一训练运行保存的固定 train/val 时间戳列表 |
| `limit` | 限制样本数，适合快速检查，不适合正式评估 |
| `check_data_only` | 仅做数据和监督检查，不开始训练 |

## 8. 目录中的训练代码

| 文件 | 作用 |
|---|---|
| `scripts/train.py` | 统一配置入口与训练器路由 |
| `configs/train.yaml` | 默认配置与实验 profile 模板 |
| `scripts/finetune_rgb_nir_depth.py` | 深度图监督，包括稀疏/稠密深度 |
| `scripts/finetune_rgb_nir_pseudo_disp.py` | RGB/NIR 伪视差及强度输入 LiDAR 监督 |
| `scripts/finetune_rgb_nir_dolp_pim_pseudo_disp.py` | 基础 DoLP-PIM 训练和仅训练融合模块模式 |
| `scripts/finetune_rgb_nir_pseudo_disp_pim_dolp.py` | 多种 DoLP、偏振、双代价体及输入融合架构 |
| `scripts/pseudo_lidar_loss.py` | 稀疏 LiDAR 视差和局部深度辅助损失 |
| `scripts/stereo_crop_augmentation.py` | 同步双目、偏振与监督标签裁剪 |

旧的 `scripts/finetune_*` 实验启动包装器与根目录 `RUN_*.md` 已合并入 YAML profile 和本 README。已有命令应改为 `scripts/train.py --profile ...`；训练器自身的参数和检查点行为保持对应任务的语义。

## 9. 结果推理

训练出的 `best_model.pt` 可用于本仓库的 RGB/NIR 微调评估脚本。不同架构需要配套的 DoLP/AoLP 输入；零 DoLP 控制模型应在评估时也保持零 DoLP 设置。单目点云等常规 FFS 推理参数和 TensorRT 导出方式见上游 FFS README 及 `scripts/run_demo.py`、`scripts/make_onnx.py`。

### 验证集精度与 GPU 推理速度

整合训练入口没有修改验证入口，仍使用 `scripts/infer_rgb_nir_multi_model_val.py`。`--net` 后依次是显示名称和微调 checkpoint；名称 `"RGB/NIR"` 要加引号，不要把 Markdown 的 `**` 复制到终端。可以重复 `--net NAME PATH` 对比多个模型；各模型使用独立计时器和预热。

在仓库根目录执行下面示例（物理 GPU 1，22 次 refinement）：

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/infer_rgb_nir_multi_model_val.py \
  --net "RGB/NIR" "./finetune_rgb_nir_separate_encoders_crop384x512_20/best_model.pt" \
  --val-manifest "./finetune_dolp_pim_pseudo_full/val.txt" \
  --base-model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --output-dir "./20epoch_iter22" \
  --valid-iters 22 \
  --benchmark-warmup 10 \
  --benchmark-repeats 1 \
  --gpu 0
```

路径按服务器实际位置填写。`CUDA_VISIBLE_DEVICES=1` 让进程只看见物理 GPU 1，因此进程内部选择 `--gpu 0`。如果要测物理 GPU 0，改环境变量为 `CUDA_VISIBLE_DEVICES=0`。

这里使用整帧验证，不沿用训练随机 crop；速度报告中的 `input_shapes` 记录真正送入网络的张量尺寸（含对齐到 32 倍数的 padding）。上例 checkpoint 不使用偏振；即使 `val.txt` 包含 DoLP 路径，也不会给纯强度模型增加偏振输入。请确认该清单是你想评估的固定验证集；严格检查本模型自身验证集时可省略 `--val-manifest`，脚本自动读取 checkpoint 同目录 `val.txt`。不要误用包含本模型训练样本的其他实验验证清单。

未指定 `--valid-iters` 时使用 checkpoint 记录值（旧 checkpoint 无记录时为 22）；比较 **8 次和 22 次**时，用同一 checkpoint、同一验证清单和不同输出目录，分别设置 `--valid-iters 8` / `22`，同时比较深度误差与速度。8 次推理不需要重训权重。

新增参数：

| 参数 | 默认值 | 用途 |
|---|---:|---|
| `--benchmark-warmup` | 10 | 每个模型、每种输入形状的首次计时前，执行不计时预热；包括首用编译 |
| `--benchmark-repeats` | 1 | 每幅验证图的计时前向次数，指标使用最后一次预测；设为 3 可增加测速样本 |
| `--no-previews` | 关闭 | 不生成对比预览图；仍保存预测、指标和测速结果 |
| `--limit` | 全部 | 仅验证前 N 个样本；快速测速可先设 20，正式精度评估应跑完整验证集 |

每个模型完成后，终端会打印实测的 `GPU forward: mean=... ms, p50=... ms, p90=... ms, FPS=...`，并输出：

- `inference_speed.json`：每个模型的 GPU 名称、PyTorch/CUDA 版本、迭代次数、输入形状、平均/P50/P90/P95 延迟、FPS 和同步主机前向时间。
- `metrics.json`：原有精度指标，加上每模型 `inference_speed` 和每幅图像的计时记录。
- `predictions/`、`preview/`：原有预测和可视化文件；`--no-previews` 只跳过后者。

FPS 为 `1000 / 平均 GPU 前向毫秒数`，batch=1。CUDA Events 围住模型前向（含模型内归一化、特征提取、代价体与 refinement，以及可能的任务提交空隙），在 GPU 输入准备完成后开始、预测拷回 CPU 前结束。**不包含读图、矫正、CPU→GPU、padding、GPU→CPU、精度计算和写盘，所以不是相机端到端 FPS。**本脚本按原有方式使用 PyTorch FP16 autocast，速度不等同于 TensorRT engine；比较时请保持硬件、迭代次数和尺寸一致。独占或尽量减少其他进程对 GPU 的争用。

`--reuse-predictions` 只重算磁盘预测的指标，不运行模型，速度报告明确写 `not_measured`，不会将读缓存速度报告为 GPU FPS。正式测速不要加这个参数。

## 引用与许可

本仓库的基础模型和项目许可请参见 [`LICENSE.txt`](LICENSE.txt) 与 [`model_card.md`](model_card.md)。使用 FFS 方法时请引用上游论文和项目页面中的 bibliographic information。


## 10. ONNX 与 Orin TensorRT 部署

微调 checkpoint 的双 RGB/NIR 光强图导出入口为 `scripts/make_rgb_nir_onnx.py`；支持纯强度和训练时 DoLP 置零的 input-PIM 模型。完整导出、输入约定、数值校验与 Orin 构建步骤见 [跨光谱 ONNX/Orin 部署指南](DEPLOY_RGB_NIR_ORIN.md)。


官方原始权重（共享编码器）的板端速度对照见 [官方权重 Orin 测速步骤](BENCHMARK_OFFICIAL_ORIN.md)，使用 `make_single_onnx.py --opset 16 --verify-ort`，与微调 engine 保持相同分辨率和迭代次数进行测试。

若 profile 显示普通 ONNX 的 GWC 代价体是主要瓶颈，可尝试 `scripts/make_plugin_onnx.py` 导出含 `com.nvidia::FFSGWCVolume` 自定义节点的模型；该实验路线的 CUDA 插件、TensorRT 8.5.2 Orin 构建与推理说明见独立板端仓库 [`ffs_cpp`](https://jihulab.com/blank6584848/ffs_cpp) 的 README。插件 ONNX 默认 opset 16，且输出配套的 C++ 推理元数据。必须在目标 Orin / JetPack 环境编译插件并构建 engine；这条路线尚未在本仓库环境验证 TensorRT 8.5.2 的 engine 解析与速度。

GWC 插件之后的迭代采样可通过 `--sampling grid --verify-sampling` 与原 `gather` 路径做对照，完整步骤见 [GridSample 对照实验](BENCHMARK_GWC_GRID_ORIN.md)。

微调 checkpoint 的优化导出使用 `make_rgb_nir_onnx.py --gwc-plugin --sampling grid`，保留微调参数、独立编码器及训练时零DoLP的融合模块；完整命令、NIR复制三通道约定和验证边界见 [微调权重优化导出](EXPORT_FINETUNED_GWC_GRID.md)。

将同一份验证集的原始 RGB/NIR、伪视差、掩码、稀疏 LiDAR 深度和标定复制到 Orin，可运行 `scripts/pack_orin_validation.py`。它生成可迁移目录、相对路径清单、SHA256 校验和及逐帧 C++ 推理配置；用法见 [Orin 验证集数据打包](PACK_ORIN_VALIDATION.md)。
