# Controlled random cropping for DoLP-PIM

Entry point: `scripts/finetune_rgb_nir_pseudo_disp_pim_dolp.py --architecture multiscale-identity`.
The model retains grayscale DoLP replicated to three channels, original ImageNet
normalization, PIM fusion at x4/x8/x16/x32, internal cat+Conv and zero-initialized
outer residual gates. Cropping is an optional training augmentation only.

## Controls

- No `--random-crop`: keep the original full-frame training behavior.
- `--random-crop --crop-size 384 512`: enable crops with height 384 and width 512.
- `--crop-prob 1.0`: every training batch is cropped (the default when enabled).
- `--crop-prob 0.5`: crop approximately half the training batches; use full frames
  for the others. The decision is shared within a batch so tensor shapes match.
- `--crop-prob 0`: no batches are cropped.
- `--crop-max-attempts 10`: retry each sample's crop if it has no valid matching
  labels after filtering; raise a clear error if every attempt is empty.

Crop dimensions must be multiples of 32, at least 64, and must fit the rectified
images. For 512x640 frames, 384x512 is a possible starting point. Dimensions are
HEIGHT WIDTH, not WIDTH HEIGHT. The crop size remains fixed throughout a run.

For each sample in a selected batch, a new origin is sampled uniformly. The
exact same window is applied to RGB, NIR, both DoLP feature inputs, pseudo
disparity and its valid mask. The crop occurs after geometric rectification and
before the model's input normalization. Only spatial selection is performed;
there is no resizing, brightness jitter, flip or change in DoLP normalization.
The original image files, label files and train/validation manifests are unchanged.

Because the left and right crop use the same origin, disparity values remain
in the same pixel units. A valid full-frame label can nevertheless point outside
the right cropped image: `x_local - disparity < 0`. These pixels are excluded
from the cropped training supervision and their stored batch disparity is set
to zero. No crop offset is added to valid disparity values. In particular, crop
width should be chosen with enough stereo overlap, not only for memory savings.

Validation always uses full rectified frames, the original sparse-LiDAR points,
the original depth evaluation range and the original MAE-based model selection.
The unchanged full-frame focal length/baseline remain correct: training loss is
in disparity units and depth validation does not use cropped images.

The crop generator is separately seeded from `--seed` and epoch number and runs
in the training process after loading batches. Repeating the same epoch and
sample order repeats its crop draws irrespective of `--workers`. The existing
trainer does not save complete RNG states, so this does not guarantee an exact
uninterrupted-run trajectory when using `--resume`.

## Run

Synchronize these two updated/new files to the server repository:

- `scripts/finetune_rgb_nir_pseudo_disp_pim_dolp.py`
- `scripts/stereo_crop_augmentation.py`

The existing identity-initialized entry point and model files are still needed.
The shared trainer exposes the controls to its other existing entry points as
well, but cropping is disabled unless explicitly requested. No inference-script
change is needed for this augmentation.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/finetune_rgb_nir_pseudo_disp_pim_dolp.py --architecture multiscale-identity \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --rgb-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_dolp" \
  --nir-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_dolp" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_infinidepth_mask_v1_epoch10" \
  --output "./finetune_pim_dolp_identity_imagenet_crop384x512_epoch5" \
  --epochs 5 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --random-crop --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Append `--check-data-only` to validate the first cropped training sample and the
full validation sample without loading a model or launching training. This also
writes split manifests under `--output`. It samples a crop for inspection when
probability is nonzero; during actual training the selected probability applies.
Logs report each printed batch's `input_hw`. `history.json` records
`train_cropped_batches` when crop mode is enabled. `run_config.json` and the
checkpoints store the augmentation settings. Start a separate output directory
for the crop experiment to compare with the full-frame run.

## Independent RGB/NIR encoders with PIM at all four scales

Run `scripts/finetune_rgb_nir_pim_all_separate_encoders_crop.py` for full
fine-tuning with independent RGB and NIR intensity encoders. The entry point
defaults to four-scale identity-initialized outer-residual PIM and synchronized
384x512 random crops with probability 1.0. It uses five epochs, batch size 1,
learning rate 1e-5 and weight decay 1e-5. Crop size, probability and the other
training settings accept command-line overrides.

Both intensity encoders start from the same pretrained FFS feature weights,
and each owns separate parameters and normalization statistics. The RGB-DoLP
and NIR-DoLP encoders also retain their independent weights. All four encoders,
left/right PIM fusion modules, residual gates and the stereo network receive
full fine-tuning. At each scale the outer residual computes
`F_out = F_intensity + gate * (F_fused - F_intensity)`, with gates initialized
to zero. Grayscale DoLP uses the existing three-channel ImageNet normalization.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/finetune_rgb_nir_pim_all_separate_encoders_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --rgb-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_dolp" \
  --nir-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_dolp" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --baseline-run "./finetune_infinidepth_mask_v1_epoch10" \
  --output "./finetune_pim_all_separate_encoders_crop384x512" \
  --epochs 5 --batch-size 1 --workers 4 --lr 1e-5 \
  --crop-size 384 512 --crop-prob 1.0 --gpu 0
```

The equivalent shared-trainer options are
`--architecture multiscale-identity --separate-encoders --random-crop --crop-size 384 512`.
Append `--check-data-only` to inspect aligned training crops and full-frame
LiDAR validation before starting a run. Training uses pseudo disparity labels
and validates on full rectified frames. `best_model.pt`, `latest.pt` and
`model_best_serialize.pth` include both independent intensity encoders.
The single-model and multi-model pseudo-validation scripts recognize these
checkpoint weights automatically. Resume with the same entry point and
`--resume PATH_TO_LATEST_PT --epochs TOTAL_EPOCHS`.
