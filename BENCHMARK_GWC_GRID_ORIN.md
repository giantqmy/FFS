# GWC 插件 + GridSample：Orin 采样方式对照

本实验保持官方 `23-36-37` 权重、640×512、8 次 refinement、max_disp=192 和 GWC 插件，只切换后续相关性采样。原插件 engine 的 `gather` 路径使用索引与乘加实现双线性插值，新 `grid` 路径使用 ONNX `GridSample`。两者都使用零填充、双线性插值和 `align_corners=True`。不需要重新训练。

`scripts/make_plugin_onnx.py` 新增 `--sampling gather|grid`，默认仍为 `gather`；`--verify-sampling` 在相同随机输入和实际 GWC 代价体下比较 PyTorch FP32 的最终视差，失败会在导出前退出。该检查不调用自定义节点的零占位结果，也不代表 TensorRT FP16 精度已验证。所有导出产物均为固定尺寸。

本地使用官方权重、固定随机种子 0、640×512、8 次迭代、max_disp=192，在关闭 TF32 的 PyTorch FP32 中实测：最终视差最大差异约 `3.82e-5 px`、平均差异约 `4.68e-6 px`。导出通过 ONNX checker，包含 1 个 GWC 自定义节点、32 个 GridSample 节点和 0 个 GatherElements 节点。该结果只验证本地随机输入下的路径一致性；尚未在 Orin TensorRT 8.5.2 实测新路径。

## 1. 训练服务器：更新、验证并导出

在 FFS 训练仓库根目录执行；`CUDA_VISIBLE_DEVICES` 可设置为实际空闲 GPU 的编号。

```bash
git pull gitlab main
```

```bash
python scripts/make_plugin_onnx.py --model_dir weights/23-36-37/model_best_bp2_serialize.pth --save_path output/official_gwc_grid_640x512 --height 512 --width 640 --valid_iters 8 --max_disp 192 --opset 16 --sampling grid --verify-sampling
```

预期打印 `Sampling parity passed`、`FFSGWCVolume nodes=1` 和 `GridSample nodes=32`。输出目录包含 `fast_foundationstereo_plugin.onnx` 和 `onnx.yaml`（元数据记录 `sampling: grid` 及数值误差）。保留原 gather 模型和 engine，避免覆盖对照结果。不要用插件 ONNX 直接做普通 ONNX Runtime 校验：ORT 不认识 TensorRT 自定义 GWC 节点。

## 2. 复制到 Orin

将整个 `output/official_gwc_grid_640x512` 文件夹复制到 Orin 的 `/home/lab622/ssd/qmy/official_gwc_grid_640x512`。确认实际文件路径：

```bash
ls -lh /home/lab622/ssd/qmy/official_gwc_grid_640x512/fast_foundationstereo_plugin.onnx
```

## 3. Orin：构建新 engine

在 `/home/lab622/ssd/qmy/ffs_cpp` 执行以下命令。沿用已成功构建旧 engine 的 `build/libffs_gwc_plugin.so`，本次无需改动或重新编译 GWC CUDA 插件。ONNX 改变，因此必须重新构建 engine。构建时不读取 YAML。

```bash
set -o pipefail
```

```bash
/usr/src/tensorrt/bin/trtexec --onnx=/home/lab622/ssd/qmy/official_gwc_grid_640x512/fast_foundationstereo_plugin.onnx --plugins=build/libffs_gwc_plugin.so --saveEngine=official_gwc_grid_640x512_iter8.fp16.engine --fp16 --memPoolSize=workspace:2048 --buildOnly 2>&1 | tee build_gwc_grid.log
```

等待最终 `PASSED`，若解析器报告 `GridSample` 不支持或形状限制，保留首个报错及附近节点信息。这条路线的 TensorRT 8.5.2 解析、数值精度和性能均以实际板端结果为准，不保证更快。

## 4. 同口径测速和 profile

与旧插件 engine 保持相同 MAXN、锁频、温度和后台任务条件；以下测速包含 H2D/D2H，不启用 CUDA Graph，与此前约184.74 ms的 GPU Compute Time 对比。

```bash
/usr/src/tensorrt/bin/trtexec --loadEngine=official_gwc_grid_640x512_iter8.fp16.engine --plugins=build/libffs_gwc_plugin.so --warmUp=1000 --duration=30 2>&1 | tee speed_gwc_grid.log
```

```bash
/usr/src/tensorrt/bin/trtexec --loadEngine=official_gwc_grid_640x512_iter8.fp16.engine --plugins=build/libffs_gwc_plugin.so --warmUp=1000 --duration=10 --dumpProfile --separateProfileRun --exportProfile=gwc_grid_profile.json 2>&1 | tee gwc_grid_profile.log
```

输出日志和 JSON 存在当前 `ffs_cpp` 目录。比较整网 GPU Compute Time 和采样相关层总耗时，不能将 PyTorch FP32 的验证时间作为 TensorRT 测速结果。之后仍需用相同真实图像比较两份 engine 的视差误差、非有限值和验证集深度指标，特别留意构建时的 FP16 权重溢出提示。
