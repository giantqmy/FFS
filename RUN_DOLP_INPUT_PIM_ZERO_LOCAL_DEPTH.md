# Original disparity losses plus local sparse-LiDAR metric-depth L1

Entry: `scripts/finetune_rgb_nir_dolp_input_pim_zero_local_depth_crop.py`.

This is a separate zero-DoLP front-end PIM experiment. It retains independent
RGB/NIR encoders, 384x512 synchronized crops, 20 epochs, and the original
pretrained FFS initialization. It is different from the preceding
`zero_lidar_crop` entry, which replaces overlapping pseudo targets with sparse
LiDAR disparity supervision.

## Loss

```text
L_total = L_initial_pseudo_SmoothL1 + L_iterative_pseudo_L1
          + lambda * L_local_LiDAR_depth
```

Both original disparity terms, their iteration weights, their resolutions and
the pseudo validity mask are unchanged. In particular, this variant does not
remove pseudo supervision at LiDAR points. The additional depth loss can
therefore disagree with pseudo labels; lambda controls their relative strength.

For every valid training LiDAR point j at (u_j,v_j) with metric Z depth Z_j,
compare each neighboring prediction Z_pred(u_j+dx,v_j+dy) to Z_j:

```text
Z_pred = fx * baseline / max(disparity.float(), lidar_min_disp)
L_k = mean over valid (point j, neighbor dx,dy) pairs of |Z_pred - Z_j|
L_local_LiDAR_depth = sum_k gamma**(N-k-1) * L_k
```

The neighborhood is square with dx,dy in [-r,r]. Default r=5 means an 11x11
window, up to 121 pairs per LiDAR center. Neighbors outside the current image
or crop are excluded instead of zero padded. Overlapping neighborhoods count
separately against each center's own target. Absolute error is taken before
reduction; this is not the error of an averaged patch depth. The screenshot's
double sum is normalized by the number of valid pairs to keep the scale
independent of LiDAR density and crop size. Iterations use the existing gamma
weights; the initial low-resolution prediction retains only its original
pseudo SmoothL1 supervision.

Default lambda is 0.02, an initial experiment setting rather than a tuned value.
The older adjacent project's combined trainer also used a 0.02 depth-loss
coefficient, but its target representation and patch aggregation differed; this
is not an exact copy. Its `box_size=5` meant a 5x5 window (radius 2). This version
uses the requested radius 5 (11x11).

Default `lidar_min_disp=0.1` px prevents division by zero. Predictions below the
floor use the capped depth and have zero derivative from the depth term there;
the unchanged pseudo losses still train those locations where labels exist.
They are not silently dropped. Nonfinite sampled predictions cause an error.
Depth conversion and reduction use float32. LiDAR center selection uses finite
0.1..200m rectified Z, ground-truth disparity in (0,max_disp), and an inside-crop
right correspondence. The actual fx/baseline comes from calibration, not a
hard-coded constant. Sparse raw uint16 depths are forward projected with the
existing z-buffer function, never interpolated as dense targets.

Neighborhood supervision assumes nearby pixels have similar depth, so it can
smooth across object boundaries. Use the same radius/weight for real-DoLP and
zero-DoLP comparisons. A radius-0 run isolates supervision at actual LiDAR pixels.

Only training keys supply gradients. Validation loss remains the original
pseudo loss and best_model.pt still uses minimum validation sparse-LiDAR MAE.
The train/validation split and zero-DoLP inference marker are unchanged, so the
existing evaluators work with the new checkpoints.

## Train

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/finetune_rgb_nir_dolp_input_pim_zero_local_depth_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --rgb-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_dolp" \
  --nir-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_dolp" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_rgb_nir_dolp_input_pim_zero_crop384x512_20" \
  --output "./finetune_rgb_nir_dolp_input_pim_zero_local_depth_crop384x512_20" \
  --lidar-loss-weight 0.02 --lidar-radius 5 --lidar-min-disp 0.1 \
  --lidar-min-depth 0.1 --lidar-max-depth 200 \
  --epochs 20 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Append `--check-data-only` for split/projection/crop checks. Start from original
FFS weights; baseline-run loads only keys. Resume only an existing run with the
same loss type, weight, radius, disparity floor, and depth range. The shared
trainer rejects incompatible resume objectives.

History includes `train_loss_pseudo`, `train_loss_lidar`,
`train_loss_lidar_weighted`, `train_lidar_valid_pixels`,
`train_lidar_neighborhood_pairs`, and `train_pseudo_pixels_replaced` (zero here).
Total training loss is not directly comparable to earlier pseudo-only loss.

For a real-DoLP counterpart, use `finetune_rgb_nir_dolp_input_pim_crop.py` with
`--lidar-loss-type local-depth --lidar-loss-weight 0.02 --lidar-radius 5`,
the same settings and split, and a distinct output directory.

Checks: `python -m unittest discover -s tests -v`.
