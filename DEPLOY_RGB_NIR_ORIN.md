# 跨光谱微调 FFS：双图 ONNX 导出与 Orin TensorRT 部署

这条部署路径接受**左 RGB、右 NIR 光强图**，不需要推理时提供 LiDAR。
LiDAR 深度损失只用于训练；网络输出仍为视差。输入图像需要在模型外完成与训练一致的双目矫正。

## 1. 先选择正确的权重

支持训练输出的 `best_model.pt` / `latest.pt`，自动恢复共享编码器或独立 RGB/NIR 编码器。

- 纯 RGB/NIR 强度模型：直接导出双图输入。
- `dolp-input-pim-zero-*` 模型：保留完整 PIM 和融合网络，把 DoLP 固定为零放在图内，外部仍只有双图输入。
- 真实 DoLP/AoLP 训练的模型：当前入口拒绝导出。省略 DoLP、删除 PIM 或强制置零会改变模型，不能作为等价部署。

`--base-model` 是最初用于微调的序列化 FFS 架构文件；`--checkpoint` 才是要部署的微调参数。导出器会严格加载所有微调参数，加载失败不会退回预训练权重。

## 2. 在训练服务器导出 ONNX

服务器应已有本仓库的训练环境，另安装：

```bash
pip install onnx onnxruntime
```

从仓库根目录运行。以下是 **宽 640 × 高 512、22 次迭代**的例子；把权重路径换成自己的实际文件，分辨率换成实际部署需要的尺寸：

```bash
python scripts/make_rgb_nir_onnx.py \
  --checkpoint /media/ddc/新加卷/hys/qmy/depth/FFS-GitLab/finetune_rgb_nir_lidar_disp_crop384x512_20/best_model.pt \
  --base-model weights/23-36-37/model_best_bp2_serialize.pth \
  --output output/onnx/rgb_nir_640x512_iter22_opset16.onnx \
  --height 512 --width 640 \
  --valid-iters 8 \
  --opset 16 \
  --verify-ort
```

默认使用 **opset 16**，以避开 TensorRT 8.5.2 不支持的 opset-17 `LayerNormalization` 节点。导出器会检查图中未保留该节点，并在 YAML 中记录实际 opset。需要新版本解析器时可显式指定 `--opset 17`；不能只改已有 ONNX 的版本号，必须重新导出。

默认从 checkpoint 读取训练时迭代次数和 `max_disp`。`--valid-iters 8` 可以导出更快的模型，但与 22 次迭代的结果不完全相同，需要重新测精度。`--max-disp` 只允许与训练设置相同，避免修改代价体范围。

当前导出为固定 batch=1、固定 H/W，H/W 均需是 32 的倍数且至少 64。不是 32 倍数的图像可在输入前 replicate padding，推理后去掉 padding；不要把训练裁剪尺寸误当作整帧部署必须采用的尺寸。应选择能覆盖实际矫正图像的尺寸，或在模型外统一缩放并同步更新标定内参。

产生两个文件：

```text
output/onnx/rgb_nir_640x512_iter22_opset16.onnx
output/onnx/rgb_nir_640x512_iter22_opset16.yaml
```

YAML 记录输入范围、形状、迭代次数、checkpoint 路径、矫正 alpha 与验证结果。
ONNX checker 会自动运行；`--verify-ort` 还会在相同随机双图上比较 PyTorch FP32 和 ONNX Runtime CPU 的视差输出。该检查不替代真实验证集的精度评估。发现不一致时命令会失败，不能仅凭存在 `.onnx` 文件判断成功。

**当前本地未提供你的微调 checkpoint，未生成针对该权重的最终 ONNX，也未在 Orin 上验证 engine。**仓库测试覆盖微调参数恢复、独立编码器、零 DoLP PIM 和 ONNX Runtime 一致性；部署前还需在目标权重、尺寸、板卡上执行本节检查。

## 3. 图的输入和输出

| 名称 | 形状/类型 | 语义 |
|---|---|---|
| `left_rgb` | `1×3×H×W`，float32 | 已矫正左 RGB，RGB 通道顺序，像素范围 0～255 |
| `right_nir` | `1×3×H×W`，float32 | 已矫正右 NIR 灰度图复制为三通道，像素范围 0～255 |
| `disparity` | `1×1×H×W`，float32 | 输入网格上的左视差，单位像素 |

ImageNet 归一化**已包含在导出的图里**；外部不要再除以 255 或减均值/除标准差。
这与旧 `make_single_onnx.py` / `run_demo_single_trt.py` 的“外部归一化”接口不同，**请使用配套 `run_rgb_nir_onnx.py`**。

矫正、padding、相机同步、输入颜色处理、有效区域掩码和深度换算在图外。

```text
深度 Z（米） = 矫正左相机 fx（像素） × baseline（米） / disparity（像素）
```

只对有限且大于零的有效视差换算。缩放图像后 fx 和视差都应采用缩放后的网格单位；不能混用原始内参。

## 4. 在 Orin 上构建 TensorRT engine

先记录目标环境：

```bash
cat /etc/nv_tegra_release
python3 -c "import tensorrt as trt; print(trt.__version__)"
/usr/src/tensorrt/bin/trtexec --help
```

把 `.onnx` 与对应 `.yaml` 复制到 Orin。**在 Orin 本机构建 engine**，不要把桌面 GPU 上生成的普通 engine 直接搬过去。

TensorRT **8.5.2** 使用 `--buildOnly`，不要使用 `--skipInference`。下面命令在 Orin 执行；每行末尾反斜杠后不要加空格：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=rgb_nir_640x512_iter22_opset16.onnx \
  --saveEngine=rgb_nir_640x512_iter22_opset16.fp16.engine \
  --fp16 \
  --memPoolSize=workspace:2048 \
  --buildOnly
```

先以固定尺寸 FP16 为起点。构建时需要足够可用内存，workspace 2048 MiB 是示例而非保证；按板卡内存与 `trtexec --help` 调整。若报参数不支持，以板上 TensorRT 版本的帮助为准。旧版 TensorRT 对 ONNX 算子的支持也可能不同，解析器报错应保留完整日志。

再基准测试：

```bash
/usr/src/tensorrt/bin/trtexec \
  --loadEngine=rgb_nir_640x512_iter22_opset16.fp16.engine \
  --warmUp=1000 --duration=30
```

记录 Orin 型号、JetPack/TensorRT 版本、电源模式、分辨率、迭代次数和精度模式。工具给出的 GPU 执行时间不包含相机读取、矫正及全部应用处理，不能直接作为整条管线 FPS。

## 5. 用真实双图运行 ONNX / engine

配套示例接受**已经矫正**的图像，不会再次矫正，也不会自动拉伸。小于导出尺寸时采用与 FFS 对齐的对称 replicate padding，然后裁掉输出 padding。图像大于导出尺寸时直接报错。

先验证 ONNX：

```bash
python scripts/run_rgb_nir_onnx.py \
  --model output/onnx/rgb_nir_640x512_iter22_opset16.onnx \
  --metadata output/onnx/rgb_nir_640x512_iter22_opset16.yaml \
  --left-rectified /data/left_rectified.png \
  --right-rectified /data/right_rectified.png \
  --output output/ort_pair
```

在安装了适配 JetPack 的 PyTorch 和 TensorRT Python 包的 Orin 上：

```bash
python scripts/run_rgb_nir_onnx.py \
  --model rgb_nir_640x512_iter22_opset16.fp16.engine \
  --metadata rgb_nir_640x512_iter22_opset16.yaml \
  --left-rectified /data/left_rectified.png \
  --right-rectified /data/right_rectified.png \
  --output output/trt_pair
```

TensorRT runner 使用 named I/O 与 `execute_async_v3`，需要支持相应 API 的 TensorRT 版本（8.5+）；具体板端兼容性仍需实测。
该示例每次调用会分配/拷贝缓冲区，适合先核验结果；生产实时管线应复用 GPU 缓冲区并处理相机同步和传输。

输出有 `disparity_pixels.npy` 和 `valid_mask.png`。同时传入正确的 `--rectified-fx` 和 `--baseline-m` 可增加 `depth_meter.npy`。

最后在**同一批真实验证图像、相同矫正/缩放/padding 和迭代次数**下对比：PyTorch FP32 → ONNX FP32 → TensorRT FP16。记录视差误差与 LiDAR 深度 MAE/RMSE；出现非有限值或明显精度变化时先定位算子/精度问题，再做迭代次数、分辨率和性能优化。


## 本次开发验证范围

43 项自动测试通过。使用本地原始 FFS 参数构造 checkpoint 格式测试文件，在 64×96、2 次迭代下验证完整图导出；另构造独立 RGB/NIR 编码器和非恒等融合残差的零 DoLP PIM 测试文件，完整导出也通过。两者 ONNX Runtime 相对 PyTorch FP32 的最大视差误差均约 6.5e-5 像素。这些是导出兼容性测试，不代表你的实际微调权重、部署分辨率或 TensorRT FP16 精度已经通过验证。
