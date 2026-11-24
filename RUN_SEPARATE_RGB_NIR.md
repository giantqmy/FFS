# Full-frame RGB/NIR fine-tuning with independent encoders

The full-frame entry point is `scripts/finetune_rgb_nir_pseudo_disp.py --separate-encoders`.
For synchronized random cropping use `scripts/finetune_rgb_nir_separate_encoders_crop.py`.
This experiment uses the RGB/NIR intensity-only pseudo-disparity baseline.
DoLP, AoLP and PIM are not inputs to this variant. The dedicated crop entry
uses synchronized 384x512 random crops during training and full rectified frames
for validation. It does not apply brightness jitter, flipping or resizing.

## Encoder change

Previously, FFS concatenated RGB and NIR along the batch dimension and applied
one shared feature extractor. The new `SeparateRGBNIRFeatures` adapter keeps
that external interface but routes the first half to `rgb_feature` and the
second half to `nir_feature`, then concatenates their four-scale outputs.

The RGB encoder retains the initial serialized FFS encoder; the NIR encoder is
a deep copy. Both start with identical weights and have independent parameters
and normalization buffers. RGB and NIR data then update their own feature
encoders. Any training-mode batch-dependent normalization sees one modality
per encoder rather than the combined RGB/NIR batch. Thus equal initialization
does not guarantee identical training-mode behavior to the original shared
encoder. Evaluation-mode outputs agree at initialization within numerical
tolerance.

The original ImageNet image normalization is applied to both inputs. The RGB
input remains three-channel; the NIR grayscale image is repeated to three
channels as before. All four feature scales use separate RGB/NIR encoders.
The remaining FFS matching, cost aggregation, context and refinement modules
are retained and fine-tuned. No second copy of the stereo network is created.

## Train

Run from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/finetune_rgb_nir_separate_encoders_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_infinidepth_mask_v1_epoch10" \
  --output "./finetune_rgb_nir_separate_encoders_crop384x512_20" \
  --epochs 20 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

`--baseline-run` reuses both training and validation keys in their saved order,
with overlap/duplicate/missing-key checks. It loads no model weights. Omitting
it retains the baseline's seeded random split. `--baseline-run` cannot be mixed
with `--limit`, and its directory must differ from `--output`.

AdamW trains both encoders and the remaining stereo modules. Default learning
rate and weight decay are each 1e-5, without a learning-rate scheduler. Optional
`--feature-lr` applies to both independent encoders; the other modules use `--lr`.
The original initial SmoothL1 and gamma-weighted iterative L1 pseudo-disparity
loss, LR mask, mixed precision setting and gradient clipping remain unchanged.
Sparse LiDAR is used for validation only; minimum validation depth MAE selects
`best_model.pt`. Model outputs also include `latest.pt` for resume and the
serialized best model. `run_config.json` records the separate-encoder model and
random crop settings. The full-frame trainer remains available without crop options.

Append `--check-data-only` to check images, label geometry, baseline split and
first validation sparse GT without loading a model or starting training.
`--resume` expects this variant's `latest.pt`; a shared-encoder checkpoint is not
compatible with strict resume. Start from the same official serialized model
with `--model` for the controlled comparison.

## Server synchronization and inference

Synchronize these files to the server repository:

- New `core/rgb_nir_separate_features.py`
- New `scripts/finetune_rgb_nir_pseudo_disp_separate_encoders.py`
- New `scripts/finetune_rgb_nir_separate_encoders_crop.py`
- Updated `scripts/finetune_rgb_nir_pseudo_disp.py`
- Updated `scripts/stereo_crop_augmentation.py`
- Updated `scripts/infer_rgb_nir_multi_model_val.py`
- Updated `scripts/infer_rgb_nir_pseudo_val.py`

The inference loaders recognize `feature.rgb_feature.*` weights and rebuild the
separate RGB/NIR feature extractor before strictly loading the checkpoint. Old
shared-encoder and PIM checkpoints retain their matching model architecture.
The new variant needs only RGB/NIR images and the normal six-column baseline
manifest; it does not require DoLP/AoLP files. Use the multi-model evaluator for
the same sparse-LiDAR depth metrics as training:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer_rgb_nir_multi_model_val.py \
  --net Separate "./finetune_rgb_nir_separate_encoders_epoch5/best_model.pt" \
  --val-manifest "./finetune_rgb_nir_separate_encoders_epoch5/val.txt" \
  --base-model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --output-dir "./separate_encoders_val" --gpu 0
```

Separate encoders add one feature extractor's parameters and optimizer state.
They may help adaptation to cross-spectral input but also increase the number
of trainable parameters; accuracy requires testing on the fixed validation set.
