# RGB/NIR-only fine-tuning with matched LiDAR disparity supervision

Entry point: `scripts/finetune_rgb_nir_lidar_disp_crop.py`.

This ablation removes DoLP and the polarization front-end, while retaining the
same pseudo-disparity plus training LiDAR disparity objective as the real-DoLP
and zero-DoLP PIM runs. Defaults are independent RGB/NIR FFS encoders, full
fine-tuning from the original FFS checkpoint, `384x512` synchronized random
crops, 20 epochs and LiDAR loss weight `1.0`. At valid LiDAR points the pseudo
label is removed and LiDAR supervises the pixel. Validation continues to use
the common rectified LiDAR depth metrics and selects the checkpoint by depth
MAE.

For a paired ablation, pass the zero-DoLP LiDAR run to `--baseline-run`; only
its train/validation keys are reused. Keep the same data roots and original
FFS initialization as in the real-DoLP run. Do not resume a polarization
checkpoint.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/finetune_rgb_nir_lidar_disp_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_rgb_nir_dolp_input_pim_zero_lidar_crop384x512_20" \
  --output "./finetune_rgb_nir_lidar_disp_crop384x512_20" \
  --lidar-loss-weight 1.0 --lidar-min-depth 0.1 --lidar-max-depth 200 \
  --epochs 20 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Append `--check-data-only` first to verify data, split reuse, LiDAR projection
and crop setup. Confirm `train_lidar_valid_pixels` is nonzero in the history.
Compare best checkpoints on the same held-out samples using depth MAE/RMSE and
delta metrics. The trainer also records pseudo disparity EPE and bad-pixel
metrics on the training labels.

Checks: `python -m unittest discover -s tests -v`.
