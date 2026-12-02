# Fast-FoundationStereo C++ 推理

基于 TensorRT 的 Fast-FoundationStereo 立体深度推理 C++ 运行时。

## 在 C++ Docker 容器内运行

**本 README 中的所有命令都应在由 [`docker/dockerfile_cpp`](../docker/dockerfile_cpp) 构建的容器内运行。** 该镜像包含 CUDA 工具包、TensorRT 10 运行时 + ONNX 解析器 + C++ 头文件、OpenCV 开发包、`trtexec`，以及带有 PyTorch / ONNX 导出工具的 Python 环境。普通的 `docker/dockerfile` 镜像**不**附带 C++ TRT 头文件，构建 C++ 目标时会失败。

环境搭建：

```bash
docker build --network host -t ffs -f docker/dockerfile_cpp .
bash docker/run_container.sh
```

`run_container.sh` 会将 `docker/` 的父目录（即仓库根目录）挂载到 `/workspace`，因此 `cd /workspace/<repo-name>/cpp` 即可进入本目录。下文所有 `cd cpp`、`cpp/build/...`、`python3 scripts/...` 和 `trtexec ...` 示例均假定当前工作目录为此目录。

```text
cpp/
+-- CMakeLists.txt
+-- README.md
+-- app/
|   +-- main.cpp                  -- ffs_depth_main：单图像推理 + 可视化
|   +-- build_single_engine.cpp   -- ffs_build_single_engine：ONNX（含 FFSGWCVolume 插件）-> .engine
|   +-- profile_speed.cpp         -- ffs_profile_speed：任一路线的延迟性能分析器
+-- include/
|   +-- ffs_depth_tensorrt.hpp
|   +-- ffs_depth_single_tensorrt.hpp
|   +-- ffs_gwc_plugin.hpp
+-- src/
    +-- ffs_depth_tensorrt.cpp
    +-- ffs_depth_single_tensorrt.cpp
    +-- gwc_volume_plugin.cpp
    +-- depth_kernels.cu
```

支持两种可互换的推理路线：

- `FFSSingleEngineInference` 加载**一个**包含 `FFSGWCVolume` 插件节点的 TensorRT 引擎。
- `FFSDepthInference` 加载**两个** TensorRT 引擎（feature_runner + post_runner），并在两者之间使用手写 CUDA 内核计算 GWC 代价体。

`ffs_depth_main` 根据引擎目录内容自动检测路线：

- 若目录中包含 `fast_foundationstereo.engine`，则使用单引擎插件路径。
- 否则使用双引擎参考路径。

两种情况下输入输出相同：

- 输入：一对立体图像加上一个内参文件（`demo_data/K.txt` 格式：第一行 9 个浮点数表示 3x3 相机矩阵，第二行 1 个浮点数表示立体基线，单位为米）。
- 输出：float32 视差（输入像素单位）、float32 深度（米），以及 PNG 可视化图像。

## 依赖

所有 C++ 构建依赖均由 [`docker/dockerfile_cpp`](../docker/dockerfile_cpp) 镜像提供（构建和进入方法见 [在 C++ Docker 容器内运行](#在-c-docker-容器内运行)）：

- CUDA 工具包（用于 `nvcc` 和 CUDA 运行时）。
- TensorRT 10 运行时、ONNX 解析器和 C++ 头文件。
- OpenCV 开发包（用于 `app/main.cpp` 中的图像 I/O 和深度可视化）。
- `trtexec`，路线 B 用它从 ONNX 构建双引擎 TensorRT 引擎。

## 构建

```bash
cd cpp
cmake -B build
cmake --build build -j
```

将生成：

- `build/libffs_gwc_plugin.so` —— FFSGWCVolume 插件的共享库（可通过 `trtexec --staticPlugins=...` 加载）。
- `build/libffs_depth_inference.a` —— 推理静态库。
- `build/ffs_build_single_engine` —— 单引擎构建器。
- `build/ffs_depth_main` —— 演示 / 推理 CLI。
- `build/ffs_profile_speed` —— 延迟性能分析器。

## 路线 A：使用 FFSGWCVolume 插件的单引擎

### A.1 导出含插件节点的 ONNX

`scripts/make_plugin_onnx.py` 导出一个 ONNX 图，其中 GWC 代价体由一个 `FFSGWCVolume` 自定义插件节点表示（在引擎构建时由 `libffs_gwc_plugin.so` 解析）：

```bash
python3 scripts/make_plugin_onnx.py \
  --model_dir weights/23-36-37/model_best_bp2_serialize.pth \
  --save_path output_plugin_onnx \
  --height 480 \
  --width 640 \
  --valid_iters 8 \
  --max_disp 192
```

将生成：

```text
output_plugin_onnx/
+-- fast_foundationstereo_plugin.onnx
+-- onnx.yaml
```

### A.2 构建单 TensorRT 引擎

```bash
cpp/build/ffs_build_single_engine \
  output_plugin_onnx/fast_foundationstereo_plugin.onnx \
  output_plugin_onnx/fast_foundationstereo.engine
```

默认启用 FP16 构建引擎。传入 `--fp32` 可禁用 FP16。传入 `--workspace-mb N` 可覆盖工作空间大小（默认 4096 MB）。

此步骤完成后，`output_plugin_onnx/` 包含运行时所需的一切：

```text
output_plugin_onnx/
+-- fast_foundationstereo.engine
+-- onnx.yaml
```

### A.3 运行推理

从仓库根目录运行：

```bash
cpp/build/ffs_depth_main \
  output_plugin_onnx \
  demo_data/left.png \
  demo_data/right.png \
  demo_data/K.txt \
  output_plugin_onnx
```

最后一个参数是输出目录（默认 `ffs_output`）。`ffs_depth_main` 发现 `output_plugin_onnx/` 中存在 `fast_foundationstereo.engine`，因此使用 `FFSSingleEngineInference`，它在推理前反序列化引擎并注册 `FFSGWCVolume` 插件。

### A.4 Python 替代方案（无需 C++ 应用即可构建引擎并运行推理）

同一个插件 ONNX 可以从 Python 端转换为引擎并端到端执行。只需从 C++ 构建中获取插件共享库（`libffs_gwc_plugin.so`），不需要 C++ 应用（`ffs_build_single_engine`、`ffs_depth_main`）。

```bash
# 1. 导出插件 ONNX
python3 scripts/make_plugin_onnx.py \
  --model_dir weights/23-36-37/model_best_bp2_serialize.pth \
  --save_path output_plugin_onnx \
  --height 480 \
  --width 640

# 2. 构建 C++ 插件共享库
cmake -S cpp -B cpp/build
cmake --build cpp/build -j

# 3. 从 Python 构建 TensorRT 引擎
python3 scripts/build_plugin_trt.py \
  output_plugin_onnx/fast_foundationstereo_plugin.onnx \
  output_plugin_onnx/fast_foundationstereo.engine

# 4. 从 Python 运行推理
python3 scripts/run_demo_plugin_trt.py \
  --model_dir output_plugin_onnx \
  --left_file demo_data/left.png \
  --right_file demo_data/right.png \
  --intrinsic_file demo_data/K.txt \
  --out_dir output_plugin_onnx
```

`build_plugin_trt.py` 和 `run_demo_plugin_trt.py` 都会自动在 `cpp/build/` 中查找 `libffs_gwc_plugin.so`。传入 `--plugin_lib /path/to/libffs_gwc_plugin.so` 可覆盖该位置。`build_plugin_trt.py` 接受 `--fp32` 和 `--workspace-mb N`，含义与 `ffs_build_single_engine` 相同。`run_demo_plugin_trt.py` 写出与 C++ 演示相同的五个输出文件（见 [输出](#输出)）。

## 路线 B：双 TensorRT 引擎（feature_runner + post_runner）

### B.1 构建两个引擎

关于如何用 `scripts/make_onnx.py` 导出 `feature_runner.onnx` / `post_runner.onnx`，然后用 `trtexec` 构建 `feature_runner.engine` / `post_runner.engine`，请参见顶层 README 中的 [两阶段 ONNX 章节](../readme.md#two-stage-onnx)。完成这些步骤后，引擎目录应包含：

```text
output_two_onnx/
+-- feature_runner.engine
+-- post_runner.engine
+-- onnx.yaml
```

两个引擎**不**使用 FFSGWCVolume 插件：GWC 代价体由 `cpp/src/depth_kernels.cu` 在两次引擎调用之间于 GPU 上外部计算，因此使用普通的 `trtexec --fp16` 构建且无需自定义插件库即可。

### B.2 运行推理

```bash
cpp/build/ffs_depth_main \
  output_two_onnx \
  demo_data/left.png \
  demo_data/right.png \
  demo_data/K.txt \
  output_two_onnx
```

`ffs_depth_main` 发现目录中没有 `fast_foundationstereo.engine`，于是回退到 `FFSDepthInference`，它先执行特征引擎，再用 CUDA 内核构建 GWC 代价体，最后执行后处理引擎。

## 输出

两种路线都会将相同的文件写入输出目录：

- `disparity.bin` —— 原始 float32 视差（输入像素单位），前缀为 int32 `[height, width]`。
- `depth_meter.bin` —— 原始 float32 深度（米），前缀为 int32 `[height, width]`。
- `depth_meter.npy` —— NumPy float32 深度（米），形状 `[height, width]`。
- `disp_vis.png` —— 左图/右图/着色视差并排可视化。
- `depth_vis.png` —— 着色深度可视化。

## 性能分析

`ffs_profile_speed` 在单对图像上端到端基准测试任一路线，使用 CUDA 事件进行 GPU 侧计时，使用 `steady_clock` 进行主机墙钟计时。它采用与 `ffs_depth_main` 相同的方式自动检测路线（引擎目录中存在 `fast_foundationstereo.engine` 则选择单引擎），也可通过 `--mode` 显式指定：

```bash
cpp/build/ffs_profile_speed <engine_dir> <left_image> <right_image> <intrinsic_file> \
    [--mode auto|two|single] [--warmup N] [--runs N] [--include-depth]
```

默认值：`--mode auto`、`--warmup 10`、`--runs 30`。使用 `--include-depth` 时，视差到深度的转换会计入计时区域（否则仅对 `infer()` 调用计时）。

### 分析单引擎

```bash
cpp/build/ffs_profile_speed \
  output_plugin_onnx \
  demo_data/left.png demo_data/right.png demo_data/K.txt \
  --mode single --warmup 20 --runs 100
```

### 分析双引擎

```bash
cpp/build/ffs_profile_speed \
  output_two_onnx \
  demo_data/left.png demo_data/right.png demo_data/K.txt \
  --mode two --warmup 20 --runs 100
```

输出类似：

```text
mode=single
image=960x540
model=640x480
warmup=20 runs=100
timed_region=infer
gpu  mean_ms=... p50_ms=... p90_ms=... min_ms=... max_ms=... std_ms=...
host mean_ms=... p50_ms=... p90_ms=... min_ms=... max_ms=... std_ms=...
```

- `gpu` 是推理流上开始/停止事件之间的 `cudaEventElapsedTime`（纯 GPU 工作）。
- `host` 是同一区域周围的 `std::chrono::steady_clock`，包含 `cudaEventSynchronize` 的开销。始终 `host >= gpu`。

如需并排比较，请用不同的引擎目录和 `--mode` 运行分析器两次，然后比较 `gpu mean_ms` 列。