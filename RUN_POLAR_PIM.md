# Joint DoLP and linear AoLP PIM training

The entry point for independent RGB/NIR encoders and random cropping is
`scripts/finetune_rgb_nir_pim_all_separate_encoders_polar_crop.py`.
It reuses the existing trainer's split, fixed pseudo-disparity labels, initial
SmoothL1 and iterative L1 losses, optimizer, clipping, and sparse-LiDAR validation.
Minimum validation depth MAE still selects `best_model.pt`.

Training defaults to synchronized 384x512 random crops with probability 1.0.
The same crop is applied to RGB, NIR, both two-channel polarization inputs,
pseudo disparity and the valid mask. Cropping preserves pixel disparity units
and masks correspondences that fall outside the right crop. Validation uses
full rectified frames. Set `--crop-size HEIGHT WIDTH` and `--crop-prob` to
override the crop settings.

## Input convention

Each camera supplies two single-channel uint8 grayscale PNGs, aligned to its
raw intensity image. Inputs must not already be rectified. Supported filenames:

- RGB DoLP: `{key}_dolp_rgb.png` or `{key}_dolp_color_rgb.png` (single-channel).
- NIR DoLP: `{key}_dolp_nir.png`.
- RGB AoLP: `{key}_aolp_rgb.png`.
- NIR AoLP: `{key}_aolp_nir.png`.

Use the DoLP and AoLP files generated with these encodings:

```python
dolp_png = (dolp * 255).astype(np.uint8)
aolp_png = ((theta + np.pi / 2) / np.pi * 255).astype(np.uint8)
```

After applying the matching left/right rectification map to each PNG, the
loader constructs exactly two float32 channels:

```python
polar[0] = dolp_png / 255.0
polar[1] = aolp_png / 255.0 * 2.0 - 1.0
```

DoLP lies in [0,1]; linear AoLP lies in [-1,1]. There is no double-angle encoding,
ImageNet mean/std, or additional normalization of the polarization input.
The RGB/NIR intensity stream retains its original FFS normalization.
Linear AoLP values are interpolated as scalars in this experiment; angular
wraparound near -90/+90 degrees remains a limitation. These two-channel values
are intended as learned features, not inputs to DPS-Net's geometric cost.

DoLP /255 only recovers the stored value. If a PNG was produced using the wrong
Stokes denominator and then clipped, normalization cannot repair it. Use
consistently generated physical DoLP for both cameras before comparing runs.

## Architecture

The original polar entry point shares its intensity encoder between RGB/NIR.
The all-feature fine-tuning entry point uses independent RGB and NIR intensity
encoders, initialized from identical copies of the pretrained FFS feature
weights. The left and right polarization encoders are independently copied
from the initial feature encoder. Their first convolution changes from 3 to
2 input channels. Each new input-channel kernel is initialized as the sum of
the old three kernels divided by two; the bias and subsequent weights are
copied. Both intensity encoders, both polarization encoders, both PIM stacks,
outer residual gates and the stereo network remain trainable.

At each native x4/x8/x16/x32 feature scale and for each camera:

```text
(Y_intensity, Y_polar) = WaveletPIM(X_intensity, X_polar)
Z = Conv1x1(concat(Y_intensity, Y_polar))
F_out = X_intensity + alpha_scale * (Z - X_intensity)
```

The four outer gate values start at zero and each is shared between left/right
at its scale, just as in the existing identity-initialized DoLP experiment.
The initial features match FFS exactly for finite inputs. The gates receive
the first loss gradient; the polarization/PIM weights receive loss gradients
as gates move away from zero. The full model is fine-tuned.

## Run

Run from the FFS repository root, using the same initial serialized FFS model
and baseline split as the previous DoLP-only experiment:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/finetune_rgb_nir_pim_all_separate_encoders_polar_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --rgb-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_dolp" \
  --nir-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_dolp" \
  --rgb-aolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_aolp" \
  --nir-aolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_aolp" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_infinidepth_mask_v1_epoch10" \
  --output "./finetune_pim_all_separate_encoders_polar_crop384x512" \
  --epochs 5 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --random-crop --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

The shared `--architecture polar` trainer remains available for full-frame runs
with a shared RGB/NIR intensity encoder. To opt into the separated encoders and
random crop while using the shared trainer, pass
`--separate-encoders --random-crop --crop-size 384 512`. The dedicated entry
above enables these options by default.

Append `--check-data-only` for geometry, path matching, split and first train/val
sample checks without model loading or GPU training. Missing AoLP files cause
an error, not a silently smaller dataset. Polarization PNGs must actually be
single-channel uint8, not pseudo-color or 16-bit images.

The new `train.txt` and `val.txt` have ten tab-separated fields:

```text
key rgb nir rgb_dolp nir_dolp rgb_aolp nir_aolp disparity mask sparse_gt_depth
```

The existing shared loop uses the `left_dolp/right_dolp` batch keys for auxiliary
inputs. In this trainer those keys contain two-channel normalized polarization
tensors, as recorded in `run_config.json`. `--resume` requires this architecture's
own `latest.pt`; DoLP-only checkpoints cannot be strictly loaded into it.

## Server files and evaluation

Synchronize all of these files to their corresponding server repository paths:

- `core/polar_inputs.py`
- `core/polar_pim_ffs.py`
- `scripts/rgb_nir_polar_dataset.py`
- `scripts/finetune_rgb_nir_pim_all_separate_encoders_polar_crop.py`
- Updated `scripts/finetune_rgb_nir_pseudo_disp_pim_dolp.py`
- Updated `scripts/infer_rgb_nir_pseudo_val.py`
- Updated `scripts/infer_rgb_nir_multi_model_val.py`

These reuse the existing `core/pim_ffs_multiscale.py` and `core/pim_fusion.py`.
Older DoLP trainer entry points keep their existing behavior. Both updated
inference loaders detect the new model from the `polar_two_channel` checkpoint
buffer. The shared `rectify_polar_inputs` function keeps training/inference
preprocessing consistent. Multi-model evaluation can compare intensity-only,
DoLP-only and DoLP+AoLP models using the new ten-field validation manifest:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer_rgb_nir_multi_model_val.py \
  --net Polar "./finetune_pim_all_separate_encoders_polar_crop384x512/best_model.pt" \
  --val-manifest "./finetune_pim_all_separate_encoders_polar_crop384x512/val.txt" \
  --base-model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --output-dir "./polar_val" --gpu 0
```

The evaluator reports pseudo-disparity EPE in pixels and the standard D1
outlier rate, where a pixel is an outlier when its disparity error exceeds
3 pixels and 5% of the ground-truth disparity. It also reports the existing
`bad1` and `bad3` rates and sparse-LiDAR depth metrics. If comparing a DoLP
model with an eight-field manifest to a DoLP+AoLP model with a ten-field
manifest, the evaluator can read the shared manifest for the DoLP model and
fall back to the polar checkpoint's sibling `val.txt`. Alternatively, pass
`--val-manifest-for MODEL_NAME PATH` once per model. All manifests must contain
the same sample keys and RGB/NIR, disparity, mask and LiDAR paths.

Since the polarization stem changes from three duplicated DoLP channels to two
different channels, this comparison includes that stem adaptation as well as
adding AoLP. It is not a strictly normalization-only ablation. No accuracy gain
is assumed before training.
