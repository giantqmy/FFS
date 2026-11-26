# Shallow PIM fusion with image decoding before FFS

For the identical model trained with DoLP inputs replaced by zeros, see
`RUN_DOLP_INPUT_PIM_ZERO.md` and its separate training entry point.

This is a separate experiment from the plain-convolution input-fusion model.
It follows the image-fusion-then-stereo layout discussed for PF-IGEV, while
reusing this repository's existing wavelet PIM instead of the paper's attention
fusion blocks. It is not an exact reproduction of the paper's APFNet.

## Per-view architecture

```text
Intensity (3ch) -> Conv3x3/ReLU -> Conv3x3/ReLU -> 16ch --+
                                                      +-> PIM -> 16ch -> image decoder
DoLP (1ch) ----> Conv3x3/ReLU -> Conv3x3/ReLU -> 16ch --+

Image decoder: Conv3x3 16->16, ReLU, Conv3x3 16->3
Fused image: clamp(intensity + 25.5 * tanh(decoded residual), 0, 255)
Fused image -> native FFS encoder -> original stereo matching and updates
```

The reused `DOLPPIMFeatureFusion(16)` contains a two-stream `WaveletPIM`,
concatenation and a 1x1 projection back to 16 channels. It performs its existing
low/high-frequency wavelet interaction and gating on shallow features at image
resolution. There is one independent PIM per view, not four per-view scales.
There are no new DenseBlocks or additional cross-attention blocks.

Image and DoLP values are divided by 255 inside the shallow CNN. DoLP uses
the same rectified grayscale PNGs and takes one of the dataset's three identical
channels. No FFS feature extractor runs before the fusion or on DoLP itself.
The final decoder convolution is zero-initialized, so the initial fused image
is exactly the original image. FFS applies its normal normalization after
fusion. Both the context path and upsampling image stem use the fused inputs.

The entry point defaults to two independent RGB/NIR FFS encoders and two
independent front-end fusion networks. All parameters are fine-tuned. This keeps
the original disparity-only sequence loss, synchronized 384x512 crops,
full-frame validation, and minimum sparse-LiDAR depth MAE checkpoint selection.
There are no additional image reconstruction, SSIM or polarization losses.

## Parameters

Counts use the existing `weights/23-36-37/model_best_bp2_serialize.pth` and
independent RGB/NIR intensity encoders. They exclude non-parameter buffers.

| Model | Additional polarization/fusion parameters | Total parameters |
| --- | ---: | ---: |
| Original four-scale DoLP-PIM | 36,331,452 | 63,379,117 |
| Shallow convolution input fusion | 20,614 | 27,068,279 |
| Shallow PIM input fusion and decoder | 32,976 | 27,080,641 |

The new PIM front end has 16,488 parameters per view, including 8,485 in the
PIM interaction module. It adds 12,362 parameters over the plain-convolution
front end while retaining the same two FFS intensity encoders.

## Train for 20 epochs

Run from the repository root and adjust server paths if needed. Reuse the
original DoLP-PIM run's sample split for a paired comparison. `--baseline-run`
loads only train/validation keys; model initialization still uses the original
FFS serialized weights, not a feature-level PIM checkpoint.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/finetune_rgb_nir_dolp_input_pim_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --rgb-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_dolp" \
  --nir-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_dolp" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_pim_all_separate_encoders_crop384x512_20" \
  --output "./finetune_rgb_nir_dolp_input_pim_crop384x512_20" \
  --epochs 20 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Append `--check-data-only` to inspect data matching and crops without starting
training. Resume only an `input-pim` checkpoint with the same entry point and
`--resume PATH_TO_LATEST_PT --epochs TOTAL_EPOCHS`. Neither a plain input-fusion
checkpoint nor an original feature-level PIM checkpoint can be resumed directly.

## Evaluate and compare

Both existing pseudo-validation scripts recognize the `input_fusion_pim`
checkpoint marker and rebuild the appropriate model. The input remains the
8-field DoLP manifest, without AoLP. Disparity and depth metrics are unchanged.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/infer_rgb_nir_multi_model_val.py \
  --net "Input-Conv" "./finetune_rgb_nir_dolp_input_fusion_crop384x512_20/best_model.pt" \
  --net "Input-PIM" "./finetune_rgb_nir_dolp_input_pim_crop384x512_20/best_model.pt" \
  --val-manifest "./finetune_rgb_nir_dolp_input_pim_crop384x512_20/val.txt" \
  --base-model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --output-dir "./compare_dolp_input_pim_20" \
  --gpu 0
```

Run local checks with
`python -m unittest discover -s tests -p test_dolp_input_fusion.py -v`.
These include both front ends, checkpoint loading, gradient flow, odd image
sizes, and checking that PIM runs before FFS feature extraction.
