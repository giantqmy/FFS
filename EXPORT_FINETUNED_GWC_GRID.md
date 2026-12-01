# 微调 RGB/NIR 权重：GWC 插件 + GridSample 导出

使用 `scripts/make_rgb_nir_onnx.py`，不要把 `best_model.pt` 交给只接受原始序列化官方模型的 `make_plugin_onnx.py --model_dir`。微调导出器先还原模型结构，再严格加载 checkpoint 的所有参数；自动识别共享或独立 RGB/NIR 编码器，并保留零DoLP模型的已学习融合模块。真实 DoLP/AoLP 模型需要额外输入，不能冒充双强度模型导出。

新增参数：

- `--gwc-plugin`：将 GWC 导出为 `com.nvidia::FFSGWCVolume`；必须在构建和加载 engine 时注册板端插件库。
- `--sampling grid`：后续相关性采样改为 GridSample，默认仍是原 Gather 路径。
- `--opset 16`：适配 TensorRT 8.5 的 LayerNorm 导出。

## 服务器导出

在 `/media/ddc/新加卷/hys/qmy/depth/FFS-GitLab` 根目录：

```bash
git pull gitlab main
```

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/make_rgb_nir_onnx.py --checkpoint "/media/ddc/新加卷/hys/qmy/depth/FFS-GitLab/finetune_rgb_nir_lidar_disp_crop384x512_20/best_model.pt" --base-model weights/23-36-37/model_best_bp2_serialize.pth --output output/onnx/rgb_nir_lidar_gwc_grid_640x512_iter8.onnx --height 512 --width 640 --valid-iters 8 --opset 16 --gwc-plugin --sampling grid
```

`CUDA_VISIBLE_DEVICES=1` 仅为示例，按空闲GPU修改。物理GPU映射后脚本默认用可见设备 `cuda:0`，不额外设置 `--device cuda:1`。

此命令保留目前测速用的8次迭代。如果服务器精度基线是22次，精度对照应另导出 `--valid-iters 22` 并修改输出文件名；不填该参数时使用 checkpoint 中的训练设置（缺失时22）。`--max-disp` 缺省读训练配置，不随意改为更小视差，显式传入不一致值会拒绝。

导出先用真实GWC数据做 PyTorch FP32 比较：checkpoint 原 Gather 路径 vs 所选路径；通过后才导出。自定义GWC节点在trace时仅返回形状占位，因此校验特意使用实际GWC，避免拿占位结果当精度验证。ONNX checker 检查节点合法性、GWC数量、GridSample数量和LayerNorm兼容性；8次、2尺度应为1个GWC和32个GridSample。验证误差与导出设置写在同名 `.yaml`。

**插件ONNX不要加 `--verify-ort`**：普通 ONNX Runtime 不认识 TensorRT 自定义GWC节点，脚本会明确拒绝。PyTorch路径比较不等于实际CUDA插件/FP16 engine的数值验证，导出后仍需在Orin跑同一验证集。

输入约定：

```text
left_rgb:   [1,3,512,640], FP32, 0..255 RGB
right_nir:  [1,3,512,640], FP32, 0..255 NIR灰度复制3次，三个通道值相同
disparity:  [1,1,512,640], 像素视差
```

ONNX内部做ImageNet归一化，外部不重复归一化。输入图像先按训练标定/alpha校正。`ffs_cpp` 已将右NIR灰度复制为3通道，左图BGR转RGB，无需手工另存三通道PNG。脚本的随机校验输入也使用NIR三通道相同的值。

## Orin 构建和测速

将 ONNX 和同名 YAML 复制到 `/home/lab622/ssd/qmy/ffs_cpp/models/`，在 `ffs_cpp` 根目录执行：

```bash
/usr/src/tensorrt/bin/trtexec --onnx=models/rgb_nir_lidar_gwc_grid_640x512_iter8.onnx --plugins=build/libffs_gwc_plugin.so --saveEngine=models/rgb_nir_lidar_gwc_grid_640x512_iter8.fp16.engine --fp16 --memPoolSize=workspace:2048 --buildOnly 2>&1 | tee build_finetuned_gwc_grid.log
```

```bash
/usr/src/tensorrt/bin/trtexec --loadEngine=models/rgb_nir_lidar_gwc_grid_640x512_iter8.fp16.engine --plugins=build/libffs_gwc_plugin.so --warmUp=1000 --duration=30 --useCudaGraph 2>&1 | tee speed_finetuned_gwc_grid.log
```

同一份板端GWC库适用于该节点，不必因为换权重重新编译插件，但必须重新构建 engine。构建不读 YAML，C++运行与评估需要同名配套 YAML。微调模型可能有独立编码器或额外融合模块，速度不保证等于官方共享编码器模型。

评估部署精度：

```bash
./build/ffs_eval --val-manifest ./orin_val_bundle/val.txt --engine models/rgb_nir_lidar_gwc_grid_640x512_iter8.fp16.engine --metadata models/rgb_nir_lidar_gwc_grid_640x512_iter8.yaml --output-dir output/eval_finetuned_gwc_grid_iter8 --name "RGB/NIR" --warmup 10 --cuda-graph
```

该分数应与**同一 checkpoint、同一迭代数、同一尺寸及alpha**的服务器结果对照，不能拿官方模型或22次迭代分数当作8次部署的严格基线。
