# Front-end PIM control with zero DoLP

For a new control that also supervises training-split LiDAR points, see
`RUN_DOLP_INPUT_PIM_ZERO_LIDAR.md`. This original entry remains pseudo-only.

Entry point: `scripts/finetune_rgb_nir_dolp_input_pim_zero_crop.py`.

This trains the same front-end shallow-convolution/PIM/image-decoder model as
the real-DoLP experiment, but replaces both DoLP input tensors with zeros inside
the model before either shallow DoLP encoder. Zeroing is active in training,
validation and inference. It does not zero the learned DoLP branch's features:
convolution biases and PIM parameters remain trainable. Both models have the
same 27,080,641 parameters, including 32,976 in the two fusion networks.

The experiment retains independent RGB/NIR FFS encoders, independent left/right
fusion networks, identity initialization of the decoded residual, original
disparity-only supervision, synchronized 384x512 training crops, and full-frame
validation. Minimum sparse-LiDAR depth MAE selects the best model. No additional
loss or data augmentation is introduced. Default training is 20 epochs.

The existing DoLP dataset and manifest are reused so sample matching, split
order and crop behavior remain comparable. DoLP image paths are still required
and decoded, but no observed DoLP values enter the network. `--baseline-run`
copies only the train/validation keys, not model weights. Start from the same
original FFS weights as the real-DoLP run for a paired training comparison.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/finetune_rgb_nir_dolp_input_pim_zero_crop.py \
  --rgb-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0" \
  --nir-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0" \
  --rgb-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/RGBS0_dolp" \
  --nir-dolp-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/NIRS0_dolp" \
  --pseudo-root "/media/ddc/新加卷/hys/qmy/depth/bevneed/FFS_pseudo_gt" \
  --sparse-gt-dir "/media/ddc/新加卷/hys/qmy/depth/bevneed/raw_left_sparse_depth_u16" \
  --model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --baseline-run "./finetune_rgb_nir_dolp_input_pim_crop384x512_20" \
  --output "./finetune_rgb_nir_dolp_input_pim_zero_crop384x512_20" \
  --epochs 20 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Add `--check-data-only` to check data alignment/crops and write manifests without
starting training. Resume a zero-DoLP run with the same entry point and
`--resume PATH_TO_LATEST_PT --epochs TOTAL_EPOCHS`. Real-DoLP checkpoints are
not interchangeable with zero-DoLP checkpoints under strict resume/loading.

The shared trainer supports `--architecture input-pim --zero-dolp` too. The
flag is rejected for other architectures. `run_config.json` records the mode
and each checkpoint stores an `input_pim_zero_dolp` buffer, so both existing
evaluation scripts reconstruct the zero-input behavior automatically:

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/infer_rgb_nir_multi_model_val.py \
  --net "PIM-real-DoLP" "./finetune_rgb_nir_dolp_input_pim_crop384x512_20/best_model.pt" \
  --net "PIM-zero-DoLP" "./finetune_rgb_nir_dolp_input_pim_zero_crop384x512_20/best_model.pt" \
  --val-manifest "./finetune_rgb_nir_dolp_input_pim_zero_crop384x512_20/val.txt" \
  --base-model "./weights/23-36-37/model_best_bp2_serialize.pth" \
  --calibration-file "./demo_data/rgb_nir_stereo_calibration.json" \
  --output-dir "./compare_input_pim_real_zero_20" \
  --gpu 0
```

This is training a separate zero-input control from scratch initialization. It
is different from feeding zero DoLP only at inference to a real-DoLP-trained
model; the two experiments address different questions.
