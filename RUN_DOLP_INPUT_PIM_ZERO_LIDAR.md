# Zero-DoLP input PIM with pseudo-disparity and training LiDAR supervision

For the separate variant that preserves both original disparity loss terms
and the pseudo mask, then adds radius-5 local metric-depth L1, see
`RUN_DOLP_INPUT_PIM_ZERO_LOCAL_DEPTH.md`.

Entry point: `scripts/finetune_rgb_nir_dolp_input_pim_zero_lidar_crop.py`.

This is the first control experiment for changing supervision. It keeps the
zero-DoLP front-end PIM, independent RGB/NIR FFS encoders, full fine-tuning,
384x512 synchronized crops, 20 epochs and the existing original FFS weight
initialization. It adds LiDAR supervision only on training sample keys.
The architecture and 27,080,641 trainable parameters remain unchanged.

## Existing implementations reused

- `scripts/finetune_rgb_nir_sparse_depth.py` and
  `scripts/finetune_rgb_nir_sparse_depth_lidar_metrics.py` are older sparse-depth
  training entries. They are not a combined pseudo+LiDAR trainer.
- `rectify_sparse_left_depth` in `finetune_rgb_nir_depth.py` decodes camera-Z
  depth, forward-projects the samples into the rectified left grid, and retains
  the nearest depth on pixel collisions. The new experiment uses this same
  geometry path as validation. Input depth is uint16 in metres times 256.
- The neighboring Pixel_aligned_RGB_NIR_Stereo project contains a combined
  disparity/depth-loss option in `train_model/ddp_raft_alter.py`, but that loss
  consumes its own target representation and its coefficient is not copied.

## Loss and priority

Let `M_lidar` contain finite LiDAR depths within `--lidar-min-depth` and
`--lidar-max-depth`, converted to disparity `fx * baseline / rectified_Z`.
Only positive disparities smaller than `max_disp` whose right correspondence
lies inside the current image/crop are trainable. Cropping does not change
focal length or disparity units.

At every usable LiDAR point remove the pseudo target, including when the two
targets happen to agree. The original pseudo loss supervises the remaining
`M_pseudo & ~M_lidar` pixels. This avoids contradictory gradients and double
supervision at overlaps, while allowing LiDAR to supervise pixels without any
valid pseudo label.

```text
L_train = L_pseudo_outside_lidar + lidar_loss_weight * L_lidar
```

Both terms contain initial-prediction SmoothL1 and gamma-weighted iterative L1
in disparity pixel units. For the sparse LiDAR initial term, upsample the
predicted initial disparity bilinearly to the full input grid and convert its
pixel scale before sampling LiDAR locations. Do not downsample sparse LiDAR
targets, as that would discard most measurements. The existing pseudo initial
loss is unchanged and operates at its original initial-prediction resolution.
The two losses normalize their own valid pixels independently. A single batch
without usable LiDAR has a zero LiDAR term; an entire training epoch with no
usable LiDAR raises an error.

The new entry defaults to `--lidar-loss-weight 1.0`. This is an explicit initial
experiment weight, not a tuned setting. `--lidar-loss-weight 0.1` or other
positive overrides change its contribution. `--lidar-min-depth 0.1` and
`--lidar-max-depth 200` are independent from the validation range flags.
The shared trainer defaults to weight zero, preserving previous experiments.

Only training LiDAR contributes gradients. Validation retains its original
pseudo-disparity loss and all-valid-LiDAR depth metrics, with minimum validation
depth MAE selecting the best checkpoint. Validation LiDAR is never passed to
the combined training loss. The split setters reject training/validation index
overlap. Metrics on a future held-out test set should be reported separately.

Logs/history include `train_loss_pseudo`, `train_loss_lidar`,
`train_loss_lidar_weighted`, `train_lidar_valid_pixels`, and
`train_pseudo_pixels_replaced`. `train_loss` is the combined objective; its
value is not directly comparable to the old pseudo-only training loss.
`train_disp_mae_px` still measures the original pseudo-label mask, for continuity.
`run_config.json` stores the loss weight, projection, masks and priority policy.

## Run from the repository root

Start a fresh run from the original pretrained FFS weights. Reuse the existing
zero-DoLP experiment's manifests only for train/validation keys. Do not resume
its pseudo-only optimizer/checkpoint into this new objective. Resume checks
reject changes to LiDAR weight or training depth range.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/finetune_rgb_nir_dolp_input_pim_zero_lidar_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --rgb-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_dolp" \
  --nir-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_dolp" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_rgb_nir_dolp_input_pim_zero_crop384x512_20" \
  --output "./finetune_rgb_nir_dolp_input_pim_zero_lidar_crop384x512_20" \
  --lidar-loss-weight 1.0 --lidar-min-depth 0.1 --lidar-max-depth 200 \
  --epochs 20 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Append `--check-data-only` before training to verify the split, projected
training LiDAR and synchronized crop. During training, ensure
`train_lidar_valid_pixels` is nonzero. Existing single-/multi-model evaluators
already detect the zero-DoLP model; no new inference architecture is required.

The real-DoLP counterpart is also supported by the existing
`finetune_rgb_nir_dolp_input_pim_crop.py` entry with the same positive
`--lidar-loss-weight`, ranges, split, original pretrained weights and a new
output directory. Compare that run against this zero-input control to isolate
polarization's contribution under identical supervision.

Checks: `python -m unittest discover -s tests -v`.
