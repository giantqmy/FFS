# 将服务器验证集打包到 Orin

`scripts/pack_orin_validation.py` 按已有 `val.txt` 收集文件到一个新子目录。它不加载模型，不依赖 PyTorch/CUDA，只需要 Python 标准库；不重新切分数据，不修改原始图像或标签。支持 6 列双强度清单，也支持 8/10 列偏振清单；后者会保留 DoLP/AoLP 文件，但当前 `ffs_cpp` 仍只读取 RGB/NIR。

## 服务器运行

在训练仓库根目录执行。以下 `--val-manifest` 替换为本次确实要对比的 `val.txt`，不要重新生成 split。`--calibration-file` 应与服务器原推理命令相同。

```bash
git pull gitlab main
```

```bash
python scripts/pack_orin_validation.py --val-manifest ./finetune_dolp_pim_pseudo_full/val.txt --calibration-file ./demo_data/rgb_nir_stereo_calibration.json --output ./output/orin_val_bundle --archive
```

可先加 `--dry-run` 检查路径、样本数和大小，不复制数据。正式执行会复制、生成清单和 SHA256 校验和，并生成 `output/orin_val_bundle.tar.gz`；文件较多时压缩需要一些时间。目标目录或压缩包已存在会报错，避免混合不同验证集。需要再次打包时指定新目录名。

清单必须是 Tab 分隔，与你粘贴的 `# key rgb nir disparity mask sparse_gt_depth` 格式相同。绝对路径原样读取；相对源路径默认相对于源清单目录，若旧清单使用仓库工作目录作为基准，增加 `--source-root .`。

脚本先检查全部文件是否存在，缺少某帧会报错而不是静默跳过。样本数量与顺序完全沿用原清单。伪标签几何元数据默认从每个 disparity 路径向上两级的 `metadata.json` 查找，例如 `FFS_pseudo_gt/metadata.json`。它必须包含 `alpha`、`P_left`、`P_right`；也可使用 `--pseudo-metadata /path/to/metadata.json` 指定。脚本检查选中元数据之间的 alpha 和投影矩阵是否一致，但不会重新求解标定或计算矩阵来验证源标定与伪标签的匹配程度；务必使用原验证实验的标定。

若源数据确实没有伪标签元数据，只能通过 `--alpha 原实验值` 显式指定，不能猜测 alpha。源标定中的 alpha 不会代替原实验的 alpha。复制出的 `calibration.json` 使用选定 alpha；原标定文件逐字节备份在 `geometry/source_calibration.json`。

## 包含的数据

```text
orin_val_bundle/
├── raw/rgb/<key>/...png
├── raw/nir/<key>/...png
├── labels/disparity/<key>/...npy
├── labels/mask/<key>/...png
├── labels/sparse_gt_depth/<key>/...png
├── geometry/                     # 源标定和伪标签几何元数据备份
├── calibration.json              # 供板端使用的标定，alpha 已明确
├── val.txt                       # 相对于本目录的迁移清单
├── source_val.txt                # 原清单，仅用于溯源
├── bundle.json                   # 样本索引、文件源路径及哈希
├── files.sha256
├── cpp_configs/<key>.yaml         # 原始输入，校正一次
├── run_ffs_cpp.py                 # 用现有 C++ CLI 批量推理
└── README_中文.md
```

`disparity` 是伪视差，不是 LiDAR 真实视差；它已在矫正左图网格上，不能再次矫正。`sparse_gt_depth` 是原始左相机网格上的 LiDAR 深度，编码 `depth_m = uint16 / 256`，零值无效。将它与部署结果比较前，必须按服务器验证器的 `rectify_sparse_left_depth` 做前向投影和深度旋转，不能直接按原图像素比，也不能只做普通图像 remap。

如果要直接对照 PyTorch 和 engine 的输出，可额外使用 `--reference-dir` 将服务器已经算好的、某一个模型的预测带走：

```bash
python scripts/pack_orin_validation.py --val-manifest ./finetune_dolp_pim_pseudo_full/val.txt --calibration-file ./demo_data/rgb_nir_stereo_calibration.json --reference-dir /path/to/server_eval/predictions/MODEL_SLUG --output ./output/orin_val_bundle_with_reference --archive
```

该目录应含 `disparity_npy/<key>_disp_px.npy`、`depth_npy/<key>_depth_m.npy` 和 `valid_mask/<key>_valid.png`，与 `infer_rgb_nir_multi_model_val.py` 的输出格式一致。只复制本次验证清单中的帧，任意缺失都会报错。参考预测独立放在 `reference/`，不会冒充真值。

## 复制到 Orin 后

用 scp、rsync 或文件管理器把压缩包传至 Orin 的 `~/ssd/qmy/ffs_cpp`。解压：

```bash
tar -xzf orin_val_bundle.tar.gz
```

校验文件完整性（在数据包目录下执行）：

```bash
cd orin_val_bundle
```

```bash
sha256sum -c files.sha256
```

在此目录调用现有的 `ffs_cpp/build/ffs_infer` 做逐帧推理和可视化，engine 和 metadata 使用匹配的实际绝对路径：

```bash
python3 run_ffs_cpp.py --binary /home/lab622/ssd/qmy/ffs_cpp/build/ffs_infer --engine /home/lab622/ssd/qmy/ffs_cpp/fast_foundationstereo_gwc_fp16.engine --metadata /home/lab622/ssd/qmy/official_gwc_plugin_640x512/onnx.yaml
```

结果放在 `orin_val_bundle/predictions/<key>/`，包含 `disparity_pixels.npy`、`depth_meter.npy`、`disparity_vis.png`、`depth_vis.png`、矫正图和 `run.yaml`。同一批处理每帧启动一次 CLI，适合精度和可视化核对，不能作为连续视频 FPS 测试。

如需整个数据集的 EPE/D1、LiDAR MAE/RMSE/δ 指标和误差可视化，更新板端仓库后直接用新增的 `build/ffs_eval --val-manifest ./orin_val_bundle/val.txt --engine ... --metadata ... --output-dir ...`，无需先运行 `run_ffs_cpp.py`。它复用一次 engine 加载，并按服务器相同规则累计指标，详见 [板端评估指南](https://jihulab.com/blank6584848/ffs_cpp/-/blob/main/EVALUATION_%E4%B8%AD%E6%96%87.md)。

要判断部署掉点，PyTorch 与 engine 必须使用同一权重架构、迭代次数、max_disp、尺寸、alpha 和指标口径。官方权重与微调权重的结果不能作为单纯 FP16 部署损失对照。此前 engine 有 FP16 溢出警告，检查实际视差有限性和误差也很必要。
