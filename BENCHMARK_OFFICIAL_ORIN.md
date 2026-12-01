# 官方原始 FFS 权重在 Orin 上的速度对照

官方 README 提供 `scripts/make_single_onnx.py` 单 ONNX 路线，使用原始序列化 FFS 权重，例子设置为 8 次 refinement、最大视差 192、宽640高480：
https://github.com/NVlabs/Fast-FoundationStereo#single-onnx

本仓库为该脚本补充 `--opset 16`（默认）和 `--verify-ort`，适配 Orin 的 TensorRT 8.5.2。模型仍是原始共享编码器 FFS，不加载微调 checkpoint。

## 1. PC / 训练服务器导出

先在本仓库根目录更新代码并安装 ONNX 依赖：

```bash
git pull gitlab main
python -m pip install onnx onnxruntime
```

为与现有微调 engine 公平比较，先使用同样的 **640×512、8 次、max_disp 192**。不要使用 `official_eval.pt`，直接加载官方原始 `.pth`：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/make_single_onnx.py --model_dir weights/23-36-37/model_best_bp2_serialize.pth --save_path output/official_640x512_iter8 --height 512 --width 640 --valid_iters 8 --max_disp 192 --opset 16 --onnx_name official_640x512_iter8_opset16 --verify-ort
```

CUDA_VISIBLE_DEVICES 改成实际可用的 GPU。导出本身会执行 PyTorch 前向；服务器有任务时会变慢，但不会因此把慢速计时写进 engine。后续 engine 应在 Orin 本机构建，避开其他计算任务以免影响 tactic 测量。

生成配套文件：

```text
output/official_640x512_iter8/official_640x512_iter8_opset16.onnx
output/official_640x512_iter8/official_640x512_iter8_opset16.yaml
```

脚本检查 ONNX、确认 opset16 无 LayerNormalization 节点，并通过 `--verify-ort` 比较 ONNX Runtime CPU 与原始 PyTorch FP32 的随机双图结果。成功会打印导出路径和误差；失败不要仅凭文件存在判断成功。重复导出请换文件名或先备份旧文件。

如果之后要对齐官方 README 的输入尺寸，改为 `--height 480 --width 640`，同时换输出目录和文件名（如 `official_640x480_iter8_opset16`）。这是另一次导出/engine 构建，不要与512高的结果混为一谈。

## 2. 复制到 Orin 并构建

将 ONNX 与 YAML 一起放到板端同一目录。在该目录执行以下单行命令（TensorRT 8.5.2）：

```bash
set -o pipefail; /usr/src/tensorrt/bin/trtexec --onnx=official_640x512_iter8_opset16.onnx --saveEngine=official_640x512_iter8_opset16.fp16.engine --fp16 --memPoolSize=workspace:2048 --buildOnly 2>&1 | tee build_official_iter8.log
```

保留默认 FP32 输入/输出，内部允许 FP16。使用 `--buildOnly`，不是 `--skipInference`。首次构建可能耗时较长；以最终 PASSED 和保存结果为准。

## 3. 与现有微调 engine 使用相同命令测速

官方权重：

```bash
/usr/src/tensorrt/bin/trtexec --loadEngine=official_640x512_iter8_opset16.fp16.engine --warmUp=1000 --duration=30 2>&1 | tee speed_official_iter8.log
```

微调权重：

```bash
/usr/src/tensorrt/bin/trtexec --loadEngine=rgb_nir_640x512_iter8_opset16.fp16.engine --warmUp=1000 --duration=30 2>&1 | tee speed_finetuned_iter8.log
```

不要同时运行这两条。在相同板卡电源模式、无其他GPU任务、温度稳定时先后测试，必要时交换测试顺序，比较 GPU Compute Time、Latency、Throughput。若使用 CUDA Graph，两边都加相同的 `--useCudaGraph`；不要一边开一边关。

这能比较原始共享编码器官方权重与微调模型在当前 TensorRT 路线的实际板端速度，但并非只改变权重数值的严格消融：微调模型可能使用独立编码器；另外，微调导出器固定 low_memory=True，而官方单ONNX脚本保留基础模型设置，对应相关性采样路径也可能不同。不能把所有差异都归因于微调或独立编码器。论文3090数字也不能作为Orin必达速度。

## 4. 输入约定不同

官方单ONNX输入名是 `left_image` / `right_image`，并且**归一化在图外**：

```text
normalized = (pixel_0_255 - mean) / std
mean = [123.675, 116.28, 103.53]
std  = [58.395, 57.12, 57.375]
```

微调导出入口 `make_rgb_nir_onnx.py` 的名称是 `left_rgb` / `right_nir`，归一化在图内。不要混用两者的真实图像预处理。`trtexec` 随机输入测速不需要手工处理这些图像，但该测试也不验证真实预测精度。

板端 `ffs_cpp` 目前针对微调导出的新接口编写，会拒绝官方单ONNX engine 的旧输入名；本次只用 `trtexec` 测官方 engine 速度即可。需要运行真实图像时再使用与官方接口匹配的程序。
