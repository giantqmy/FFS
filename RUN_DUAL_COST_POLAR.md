# FFS intensity and polarization cost volumes

Run `scripts/finetune_rgb_nir_dual_cost_polar.py` to fine-tune FFS with two
independently constructed stereo cost volumes. The design follows the separate
`rgb_corr_fn` and `pol_corr_fn` in DPS-Net's `core/dps_net.py` and their joint
use by the recurrent update block in `core/update.py`.

## Model

| Component | Inputs | Weight sharing |
| --- | --- | --- |
| Intensity feature encoder | Left RGB and right NIR | Shared by default; optional independent RGB/NIR weights |
| Polarization feature encoder | Left and right `[DoLP, AoLP]` | Shared between cameras, independent of intensity |
| Intensity cost branch | Left/right intensity features | Original FFS projection and 3D aggregation |
| Polarization cost branch | Left/right polarization features | Separate projection and 3D aggregation |
| Context and upsampling | Intensity features and left intensity image | Original FFS modules |

Each branch constructs its own group-wise correlation and concatenation volume
at quarter resolution, on the same disparity grid. Both use FFS's aggregation
structure, with their own modality's features supplying aggregation attention.
Each branch also builds its own all-pairs correlation pyramid. At every GRU
iteration the two geometry pyramids are sampled at the current disparity and
their matching evidence is concatenated into the motion encoder.

The left intensity features supply the FFS context network and initial hidden
state. Initial disparity comes from the intensity volume classifier. The
pretrained motion encoder's input convolution is extended with polarization
input columns initialized to zero. The initial intensity response is preserved,
and training learns the new polarization contribution. Polarization-branch
gradients start flowing as those columns become nonzero. All parameters are
trainable, including both encoders, both cost branches and the recurrent network.

The intensity encoder retains the pretrained weights. The polarization encoder,
projection and aggregation modules start from independent copies. Its input
convolution accepts two channels using the existing polar-stem conversion.
This experiment adopts DPS-Net's dual-correlation structure. It uses the FFS
recurrent updater and existing pseudo-disparity loss. DPS-Net's additional
AoLP surface-normal optimization stage is outside this architecture.

## Data and training

The input dataset, filenames and PNG conventions match `RUN_POLAR_PIM.md`.
DoLP is decoded as `PNG / 255` and AoLP as `2 * PNG / 255 - 1`. Their two-channel
tensors feed the shared polarization encoder. Linear AoLP rectification retains
the existing scalar interpolation behavior at the angular wrap boundary.
RGB/NIR use FFS ImageNet normalization.

The dedicated entry point defaults to synchronized random crops of 384x512
pixels during training. It applies each crop to RGB, NIR, both polarization
tensors, disparity and the valid mask, excluding matches outside the right
crop. Validation uses full rectified frames and sparse LiDAR depth MAE for
best-model selection. Default training settings are 5 epochs, batch size 1,
learning rate 1e-5 and weight decay 1e-5. Optional `--feature-lr` applies to both
feature encoders. Projection, aggregation and recurrent parameters use `--lr`.

Run from the repository root after updating the paths as needed.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/finetune_rgb_nir_dual_cost_polar.py \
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
  --output "./finetune_rgb_nir_dual_cost_polar_crop384x512" \
  --epochs 5 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Append `--check-data-only` to validate matching files, rectification geometry,
the saved baseline split and synchronized crops. The shared trainer also accepts
`--architecture dual-cost`, with full-frame training as its default.

To compare dual-cost matching while giving RGB and NIR independent intensity
encoders, use `scripts/finetune_rgb_nir_dual_cost_polar_separate_encoders_crop.py`.
It keeps the polarization encoder shared between left and right views. For a
20-epoch run, use the same paths above and change the entry point/output/epoch
arguments as follows:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/finetune_rgb_nir_dual_cost_polar_separate_encoders_crop.py \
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
  --output "./finetune_rgb_nir_dual_cost_polar_separate_encoders_crop384x512_20" \
  --epochs 20 --batch-size 1 --workers 4 --lr 1e-5 \
  --weight-decay 1e-5 --valid-iters 22 --max-disp 192 \
  --eval-min-depth 0.1 --eval-max-depth 200 --seed 17 --gpu 0 \
  --crop-size 384 512 --crop-prob 1.0 --crop-max-attempts 10
```

Resume this architecture's checkpoint with the same entry point and
`--resume ./finetune_rgb_nir_dual_cost_polar_crop384x512/latest.pt --epochs 10`.
State dictionaries record both branches and the expanded motion encoder.
The single-model and multi-model pseudo-validation scripts detect this
architecture and load its ten-field polarization validation manifest.
