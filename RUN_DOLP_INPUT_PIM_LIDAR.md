# Real-DoLP input PIM with pseudo-disparity and LiDAR disparity supervision

Entry point: `scripts/finetune_rgb_nir_dolp_input_pim_lidar_crop.py`.

This experiment matches the zero-DoLP LiDAR-disparity run in architecture,
independent RGB/NIR FFS encoders, full fine-tuning, original FFS initialization,
synchronized `384x512` random crops, 20 epochs, and LiDAR disparity loss. The
only intended input change is that this trainer feeds the measured DoLP images
to the front-end PIM instead of replacing them with zeros. The default LiDAR
loss weight is `1.0`; the pseudo disparity objective remains active away from
valid LiDAR pixels.

At every usable LiDAR point the pseudo target is removed, so that pixel is
supervised by LiDAR once. The training loss is the original pseudo disparity
loss outside those points plus the weighted LiDAR disparity sequence loss.
LiDAR supervision is loaded only for training split samples. Validation uses
the original pseudo-disparity loss and LiDAR depth metrics for checkpoint
selection, with the best checkpoint chosen by validation LiDAR depth MAE.

For a paired comparison, reuse the zero-DoLP LiDAR experiment's split files
with `--baseline-run`. This makes the samples and train/validation separation
identical. Start from the original pretrained FFS checkpoint; do not resume the
zero-DoLP run's checkpoint or optimizer state.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/finetune_rgb_nir_dolp_input_pim_lidar_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --rgb-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_dolp" \
  --nir-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_dolp" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_rgb_nir_dolp_input_pim_zero_lidar_crop384x512_20" \
  --output "./finetune_rgb_nir_dolp_input_pim_lidar_crop384x512_20" \
  --lidar-loss-weight 1.0 --lidar-loss-type disparity \
  --lidar-min-depth 0.1 --lidar-max-depth 200 \
  --epochs 20 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Run once with `--check-data-only` appended to verify the input paths, reused
split, LiDAR projection and crop before training. Confirm
`train_lidar_valid_pixels` is nonzero in the training history. Compare the
result against the zero-DoLP run using the same validation/test samples and
report disparity metrics and LiDAR depth metrics separately.

Checks: `python -m unittest discover -s tests -v`.

The RGB/NIR-only matched-supervision ablation is documented in
`RUN_RGB_NIR_LIDAR_DISP.md`.
