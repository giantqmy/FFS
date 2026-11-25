# Shallow DoLP input fusion before FFS

For a separate variant that places the existing wavelet PIM between the shallow
encoders and the image decoder, see `RUN_DOLP_INPUT_PIM.md`. The plain CNN
configuration documented here remains available as the control experiment.

This ablation reuses the DoLP-PIM trainer's dataset, pseudo labels, masks,
split reuse, crop augmentation, optimizer and disparity supervision. It changes
the fusion location to image space, before any FFS feature extraction.

```text
RGB + left DoLP  -> shallow CNN fusion -> RGB FFS encoder --+
                                                        +-> native FFS matching and updates
NIR + right DoLP -> shallow CNN fusion -> NIR FFS encoder --+
```

The dedicated entry point is
`scripts/finetune_rgb_nir_dolp_input_fusion_crop.py`. Its defaults are independent
RGB/NIR FFS encoders, full-model fine-tuning, synchronized 384x512 training
crops, and 20 epochs. The previous PIM and dual-cost entry points are unchanged.

## Fusion model

Each view owns one independent shallow fusion CNN:

- Image branch: two 3x3 convolutions, 3 -> 16 -> 16, with ReLU.
- DoLP branch: two 3x3 convolutions, 1 -> 16 -> 16, with ReLU.
- Concatenation and decoder: 3x3 convolutions, 32 -> 16 -> 3, with ReLU
  between them.

Both image and DoLP inputs are divided by 255 inside this CNN. The existing
dataset still supplies grayscale DoLP replicated to three channels; the fusion
CNN consumes one of those identical channels. It does not copy or run an FFS
encoder on DoLP. There is no added attention, feature-level PIM, or separate
polarization cost volume in this ablation. The two fusion networks add 20,614
trainable parameters in total.

The output is `clamp(image + 25.5 * tanh(residual), 0, 255)`. The final residual
convolution starts at zero, so the initial fused images exactly equal the
original RGB/NIR inputs. There is no additional zero-initialized gate. The
output keeps its original three channels and spatial resolution. Native FFS
ImageNet normalization happens once, after fusion. All native FFS image paths,
including the left-image upsampling stem, receive the fused images.

Only the original initial SmoothL1 and gamma-weighted iterative L1 pseudo
disparity losses are used. There are no image reconstruction, gradient, SSIM,
physical polarization or additional depth losses. Sparse LiDAR remains
validation-only, and the lowest validation depth MAE selects `best_model.pt`.

Cropping uses the existing synchronized augmentation and excludes labels whose
right correspondence falls outside the crop. Validation uses full rectified
images. `--feature-lr`, when supplied, applies only to the FFS feature encoder(s);
the shallow fusion CNNs and other stereo modules use `--lr`.

## Train for 20 epochs

Run from the repository root. Use the same DoLP images, original pretrained FFS
weights and split as the PIM experiment. `--baseline-run` copies only the sample
keys from that run's `train.txt` and `val.txt`; it does not load its PIM weights.
Adjust paths to match the server.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/finetune_rgb_nir_dolp_input_fusion_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --rgb-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_dolp" \
  --nir-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_dolp" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_pim_all_separate_encoders_crop384x512_20" \
  --output "./finetune_rgb_nir_dolp_input_fusion_crop384x512_20" \
  --epochs 20 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Append `--check-data-only` to check alignment, crop validity and the saved split
without loading the model. This still writes the train/validation manifests.
Resume only this architecture's checkpoint with
`--resume ./finetune_rgb_nir_dolp_input_fusion_crop384x512_20/latest.pt` and set
`--epochs` to the desired total epoch count. Old PIM checkpoints cannot be
resumed into this different architecture.

## Evaluate

Both existing pseudo-validation scripts recognize the `input_fusion_dolp`
checkpoint marker and reconstruct the shallow fusion networks and independent
FFS encoders automatically. The new model requires an 8-field DoLP manifest;
AoLP is not required. Metrics and preview color mapping are unchanged.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/infer_rgb_nir_multi_model_val.py \
  --net "DoLP-PIM" "./finetune_pim_all_separate_encoders_crop384x512_20/best_model.pt" \
  --net "DoLP-input-fusion" "./finetune_rgb_nir_dolp_input_fusion_crop384x512_20/best_model.pt" \
  --val-manifest "./finetune_rgb_nir_dolp_input_fusion_crop384x512_20/val.txt" \
  --base-model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --output-dir "./compare_dolp_input_fusion_20" \
  --gpu 0
```

## Local checks

```bash
python -m unittest discover -s tests -p test_dolp_input_fusion.py -v
```

These tests cover identity initialization, DoLP gradients, input validation,
separate FFS weights, evaluator checkpoint round trips, optimizer groups and
existing architecture detection. Full training still requires the server's
real dataset and CUDA environment.
