"""Fine-tune RGB/NIR FFS with DoLP fusion and unchanged pseudo supervision.

Reuse the intensity baseline's split with --baseline-run for a paired comparison.
RGB/NIR and their DoLP images are rectified together; pseudo labels stay fixed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset, default_collate


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT))

from core.pim_ffs import FastFoundationStereoPIM
from core.pim_ffs_multiscale import (
    FastFoundationStereoPIMMultiScale,
    FastFoundationStereoPIMMultiScaleIdentity,
    FastFoundationStereoPIMMultiScaleIdentityUnitRange,
)
from core.polar_pim_ffs import FastFoundationStereoPolarPIM
from core.dual_cost_ffs import FastFoundationStereoDualCost
from core.input_fusion_ffs import FastFoundationStereoInputFusion, FastFoundationStereoInputPIM
from core.rgb_nir_separate_features import SeparateRGBNIRFeatures
from rgb_nir_polar_dataset import RGBNIRPolarPseudoDataset, save_polar_manifest
from stereo_crop_augmentation import RandomStereoCrop
from finetune_rgb_nir_depth import seed_everything, sequence_loss, to_yamlable
from pseudo_lidar_loss import (
    lidar_disparity_target, pseudo_lidar_sequence_loss, pseudo_local_lidar_sequence_loss,
)
from finetune_rgb_nir_dolp_pim_pseudo_disp import RGBNIRDoLPPseudoDataset, save_manifest
from finetune_rgb_nir_pseudo_disp import (
    disparity_metrics,
    load_calibration,
    read_pseudo_metadata,
    sparse_depth_metrics,
    verify_pseudo_geometry,
)


DEFAULT_DATA_ROOT = Path("/media/ddc/新加卷/hys/qmy/depth/bevneed")
DEFAULT_OUTPUT = ROOT / "finetune_pseudo_disp_pim_dolp_epoch5"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-dir", type=Path, default=DEFAULT_DATA_ROOT / "RGBS0")
    parser.add_argument("--nir-dir", type=Path, default=DEFAULT_DATA_ROOT / "NIRS0")
    parser.add_argument("--rgb-dolp-dir", type=Path, required=True)
    parser.add_argument("--nir-dolp-dir", type=Path, required=True)
    parser.add_argument("--rgb-aolp-dir", type=Path)
    parser.add_argument("--nir-aolp-dir", type=Path)
    parser.add_argument("--pseudo-root", type=Path, required=True)
    parser.add_argument(
        "--sparse-gt-dir", type=Path,
        default=DEFAULT_DATA_ROOT / "raw_left_sparse_depth_u16",
    )
    parser.add_argument(
        "--model", type=Path,
        default=ROOT / "weights/23-36-37/model_best_bp2_serialize.pth",
    )
    parser.add_argument(
        "--calibration-file", type=Path,
        default=ROOT / "demo_data/rgb_nir_stereo_calibration.json",
    )
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--resume", type=Path, help="Resume this architecture's run from latest.pt")
    parser.add_argument(
        "--baseline-run", type=Path,
        help="Intensity run directory containing train.txt and val.txt; reuse their keys",
    )
    parser.add_argument(
        "--output", type=Path,
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--feature-lr", type=float)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--valid-iters", type=int, default=22)
    parser.add_argument("--max-disp", type=int, default=192)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--lidar-loss-weight", type=float, default=0.0,
                        help="Training LiDAR disparity sequence-loss weight; zero keeps pseudo-only supervision")
    parser.add_argument("--lidar-min-depth", type=float, default=0.1)
    parser.add_argument("--lidar-max-depth", type=float, default=200.0)
    parser.add_argument("--lidar-loss-type", choices=("disparity", "local-depth"), default="disparity")
    parser.add_argument("--lidar-radius", type=int, default=5,
                        help="Local depth supervision radius; 5 means an 11x11 square")
    parser.add_argument("--lidar-min-disp", type=float, default=0.1,
                        help="Disparity floor in px for stable local depth conversion")
    parser.add_argument("--eval-min-depth", type=float, default=0.1)
    parser.add_argument("--eval-max-depth", type=float, default=200.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-data-only", action="store_true")
    parser.add_argument(
        "--zero-dolp", action="store_true",
        help="Replace DoLP with zeros inside input-pim during training and evaluation",
    )
    parser.add_argument(
        "--architecture",
        choices=("single-scale", "multiscale", "multiscale-identity", "multiscale-unit-range", "polar", "dual-cost", "input-fusion", "input-pim"),
        default="single-scale",
    )
    parser.add_argument(
        "--separate-encoders", action="store_true",
        help="Use independent RGB/NIR intensity encoders, including dual-cost and input fusion variants",
    )
    parser.add_argument(
        "--random-crop", action="store_true",
        help="Enable synchronized random cropping during training only",
    )
    parser.add_argument(
        "--crop-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"),
        help="Crop size in pixels; each dimension must be a multiple of 32 and >= 64",
    )
    parser.add_argument(
        "--crop-prob", type=float, default=1.0,
        help="Probability of cropping a training batch; validation always uses full frames",
    )
    parser.add_argument("--crop-max-attempts", type=int, default=10)
    args = parser.parse_args(argv)
    if args.zero_dolp and args.architecture != "input-pim":
        parser.error("--zero-dolp requires --architecture input-pim")
    if args.architecture in ("polar", "dual-cost") and (
        args.rgb_aolp_dir is None or args.nir_aolp_dir is None
    ):
        parser.error("Polarization training requires --rgb-aolp-dir and --nir-aolp-dir")
    if args.output is None:
        args.output = {
            "single-scale": DEFAULT_OUTPUT,
            "multiscale": ROOT / "finetune_rgb_nir_pim_dolp_multiscale",
            "multiscale-identity": ROOT / "finetune_rgb_nir_pim_dolp_multiscale_identity",
            "multiscale-unit-range": ROOT / "finetune_pim_dolp_multiscale_identity_unit_range",
            "polar": ROOT / "finetune_pim_polar_multiscale_identity",
            "dual-cost": ROOT / "finetune_rgb_nir_dual_cost_polar",
            "input-fusion": ROOT / "finetune_rgb_nir_dolp_input_fusion",
            "input-pim": ROOT / "finetune_rgb_nir_dolp_input_pim",
        }[args.architecture]
        if args.separate_encoders:
            args.output = args.output.with_name(args.output.name + "_separate_encoders")
        if args.zero_dolp:
            args.output = args.output.with_name(args.output.name + "_zero_dolp")
        if args.lidar_loss_weight > 0:
            suffix = "_lidar_local_depth" if args.lidar_loss_type == "local-depth" else "_lidar"
            args.output = args.output.with_name(args.output.name + suffix)
    if args.lidar_radius < 0 or not math.isfinite(args.lidar_min_disp) or not 0 < args.lidar_min_disp < args.max_disp:
        parser.error("Require lidar-radius >= 0 and finite 0 < lidar-min-disp < max-disp")
    if not math.isfinite(args.lidar_loss_weight) or args.lidar_loss_weight < 0:
        parser.error("--lidar-loss-weight must be finite and >= 0")
    if not (math.isfinite(args.lidar_min_depth) and math.isfinite(args.lidar_max_depth)
            and 0 < args.lidar_min_depth < args.lidar_max_depth):
        parser.error("Require finite 0 < lidar-min-depth < lidar-max-depth")
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs and batch-size must be >= 1; lr must be positive")
    if args.workers < 0 or args.valid_iters < 1:
        parser.error("workers must be >= 0; valid-iters must be >= 1")
    if args.feature_lr is not None and args.feature_lr <= 0:
        parser.error("--feature-lr must be positive")
    if args.weight_decay < 0 or args.max_disp < 4 or args.max_disp % 4:
        parser.error("weight-decay must be >= 0; max-disp must be a positive multiple of 4")
    if not 0 < args.gamma <= 1 or not 0 < args.val_fraction < 1:
        parser.error("Require 0 < gamma <= 1 and 0 < val-fraction < 1")
    if not 0 < args.eval_min_depth < args.eval_max_depth:
        parser.error("Require 0 < eval-min-depth < eval-max-depth")
    if args.limit is not None and args.limit < 2:
        parser.error("--limit must be >= 2")
    if args.random_crop:
        if args.crop_size is None:
            parser.error("--random-crop requires --crop-size HEIGHT WIDTH")
        try:
            RandomStereoCrop(tuple(args.crop_size), args.crop_prob, args.crop_max_attempts)
        except ValueError as error:
            parser.error(str(error))
    elif args.crop_size is not None or args.crop_prob != 1.0 or args.crop_max_attempts != 10:
        parser.error("Crop settings require --random-crop")
    if args.baseline_run is not None:
        if args.limit is not None:
            parser.error("--baseline-run cannot be combined with --limit")
        if args.output.resolve() == args.baseline_run.resolve():
            parser.error("--output must differ from --baseline-run")
    return args


def read_split_keys(path: Path) -> list[str]:
    keys = []
    seen = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key = line.split("\t", 1)[0].strip()
        if key in seen:
            raise ValueError(f"Duplicate key in {path}: {key}")
        seen.add(key)
        keys.append(key)
    if not keys:
        raise ValueError(f"Empty split: {path}")
    return keys


def split_indices(dataset, args: argparse.Namespace) -> tuple[list[int], list[int]]:
    if args.baseline_run is not None:
        train_keys = read_split_keys(args.baseline_run / "train.txt")
        val_keys = read_split_keys(args.baseline_run / "val.txt")
        overlap = set(train_keys) & set(val_keys)
        if overlap:
            raise ValueError(f"Baseline train/val keys overlap: {sorted(overlap)[:5]}")
        key_to_index = {sample[-1]: index for index, sample in enumerate(dataset.samples)}
        missing = (set(train_keys) | set(val_keys)) - set(key_to_index)
        if missing:
            raise ValueError(f"Baseline split keys missing from current data: {sorted(missing)[:5]}")
        return (
            [key_to_index[key] for key in train_keys],
            [key_to_index[key] for key in val_keys],
        )
    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    if args.limit is not None:
        indices = indices[:args.limit]
    if len(indices) < 2:
        raise ValueError("At least two matched samples are required")
    val_count = min(len(indices) - 1, max(1, int(len(indices) * args.val_fraction)))
    return indices[val_count:], indices[:val_count]


def build_optimizer(model, args: argparse.Namespace):
    if args.feature_lr is None:
        return torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        )
    if isinstance(model, FastFoundationStereoDualCost):
        encoders = (model.base_model.feature, model.polar_branch.feature)
    elif isinstance(model, FastFoundationStereoInputFusion):
        encoders = (model.base_model.feature,)
    else:
        adapter = model.base_model.feature
        encoders = (adapter.primary_feature, adapter.dolp_feature_left, adapter.dolp_feature_right)
    feature_params = [parameter for encoder in encoders for parameter in encoder.parameters()]
    feature_ids = {id(parameter) for parameter in feature_params}
    other_params = [parameter for parameter in model.parameters() if id(parameter) not in feature_ids]
    return torch.optim.AdamW(
        [{"params": feature_params, "lr": args.feature_lr},
         {"params": other_params, "lr": args.lr}],
        weight_decay=args.weight_decay,
    )


def run_phase(model, loader, optimizer, scaler, device, args, calibration, epoch, phase):
    training = phase == "train"
    crop = RandomStereoCrop(
        tuple(args.crop_size), args.crop_prob, args.crop_max_attempts,
    ) if training and args.random_crop else None
    crop_rng = random.Random(args.seed + epoch * 1000003)
    cropped_batches = 0
    model.train(training)
    totals = {
        "count": 0, "abs_sum": 0.0, "sq_sum": 0.0,
        "delta1": 0, "delta2": 0, "delta3": 0,
        "invalid_disp": 0, "clipped_disp": 0,
    }
    loss_sum = 0.0
    lidar_training = training and args.lidar_loss_weight > 0
    loss_parts = {"loss_pseudo": 0.0, "loss_lidar": 0.0, "loss_lidar_weighted": 0.0}
    lidar_pixels = 0
    replaced_pixels = 0
    neighborhood_pairs = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for step, batch in enumerate(loader, start=1):
            if crop is not None:
                batch = crop(batch, crop_rng)
                cropped_batches += int("crop_origin_xy" in batch)
            inputs = [
                batch[name].to(device, non_blocking=True)
                for name in ("left", "right", "left_dolp", "right_dolp")
            ]
            gt_disp = batch["disp"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True).bool()
            if training:
                optimizer.zero_grad(set_to_none=True)
            init_disp, predictions = model(
                *inputs, iters=args.valid_iters, test_mode=False,
                optimize_build_volume="pytorch1",
            )
            if lidar_training:
                loss_function = pseudo_local_lidar_sequence_loss if args.lidar_loss_type == "local-depth" else pseudo_lidar_sequence_loss
                local_options = dict(radius=args.lidar_radius, min_disp=args.lidar_min_disp) if args.lidar_loss_type == "local-depth" else {}
                loss, details = loss_function(
                    init_disp, predictions, gt_disp, valid,
                    batch["sparse_gt_depth"].to(device, non_blocking=True),
                    focal_baseline=calibration["fx"] * calibration["baseline"],
                    max_disp=args.max_disp, min_depth=args.lidar_min_depth,
                    max_depth=args.lidar_max_depth, gamma=args.gamma,
                    lidar_weight=args.lidar_loss_weight,
                    **local_options,
                )
                for name in loss_parts:
                    loss_parts[name] += details[name]
                lidar_pixels += details["lidar_valid_pixels"]
                replaced_pixels += details["pseudo_pixels_replaced"]
                neighborhood_pairs += details.get("lidar_neighborhood_pairs", 0)
            else:
                loss, details = sequence_loss(init_disp, predictions, gt_disp, valid, args.gamma)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss: {details}; keys={batch['key']}")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                metrics = disparity_metrics(predictions[-1], gt_disp, valid)
            else:
                metrics = sparse_depth_metrics(
                    predictions[-1], batch["sparse_gt_depth"].to(device, non_blocking=True),
                    calibration["fx"] * calibration["baseline"],
                    args.eval_min_depth, args.eval_max_depth,
                )
            for name in totals:
                totals[name] += metrics.get(name, 0)
            loss_sum += float(loss.detach())
            if step == 1 or step == len(loader) or step % 20 == 0:
                supervision_log = (
                    f"pseudo={details['loss_pseudo']:.6f} lidar={details['loss_lidar']:.6f} "
                    f"weighted_lidar={details['loss_lidar_weighted']:.6f} "
                    f"lidar_pixels={details['lidar_valid_pixels']} "
                    if lidar_training else ""
                )
                print(
                    f"epoch {epoch}/{args.epochs} {phase} {step}/{len(loader)} "
                    f"loss={details['loss']:.6f} init_disp={details['loss_init_disp']:.6f} "
                    f"iter_disp={details['loss_disp']:.6f} "
                    f"{supervision_log}"
                    f"input_hw={tuple(batch['left'].shape[-2:])}", flush=True,
                )
    result = {f"{phase}_loss": loss_sum / max(len(loader), 1)}
    count = totals["count"]
    if training:
        if lidar_training:
            if not lidar_pixels:
                raise RuntimeError("Training epoch had no usable LiDAR supervision pixels")
            result.update({f"train_{name}": value / max(len(loader), 1)
                           for name, value in loss_parts.items()})
            result["train_lidar_valid_pixels"] = lidar_pixels
            result["train_pseudo_pixels_replaced"] = replaced_pixels
            if args.lidar_loss_type == "local-depth":
                result["train_lidar_neighborhood_pairs"] = neighborhood_pairs
        if crop is not None:
            result["train_cropped_batches"] = cropped_batches
        result["train_disp_mae_px"] = totals["abs_sum"] / count if count else None
        result["train_valid_pixels"] = count
    else:
        if not count:
            raise RuntimeError("Validation produced no valid sparse-LiDAR depth pixels")
        result["val_depth_mae_m"] = totals["abs_sum"] / count
        result["val_depth_rmse_m"] = (totals["sq_sum"] / count) ** 0.5
        result["val_sparse_gt_pixels"] = count
        for name in ("delta1", "delta2", "delta3"):
            result[f"val_{name}"] = totals[name] / count
        for name in ("invalid_disp", "clipped_disp"):
            result[f"val_{name}_pixels"] = totals[name]
            result[f"val_{name}_rate"] = totals[name] / count
    return result


def main(
    *,
    argv: list[str] | None = None,
    model_class=FastFoundationStereoPIM,
    architecture_name: str = (
        "FFS_shared_S0_encoder_plus_independent_DoLP_encoders_wavelet_PIM_x4"
    ),
    fusion_description: str = (
        "left RGB+RGB-DoLP; right NIR+NIR-DoLP; native 1/4 feature scale"
    ),
    dolp_normalization: str = "(DoLP / 255 - ImageNet mean) / ImageNet std",
    dataset_class=RGBNIRDoLPPseudoDataset,
    dataset_extra_args: tuple[str, ...] = (),
    manifest_writer=save_manifest,
    auxiliary_input: str = "grayscale PNG decoded to uint8 and repeated to 3 channels for FFS stem",
    auxiliary_label: str = "DoLP",
) -> None:
    args = parse_args(argv)
    if args.architecture != "single-scale":
        model_class = {
            "multiscale": FastFoundationStereoPIMMultiScale,
            "multiscale-identity": FastFoundationStereoPIMMultiScaleIdentity,
            "multiscale-unit-range": FastFoundationStereoPIMMultiScaleIdentityUnitRange,
            "polar": FastFoundationStereoPolarPIM,
            "dual-cost": FastFoundationStereoDualCost,
            "input-fusion": FastFoundationStereoInputFusion,
            "input-pim": FastFoundationStereoInputPIM,
        }[args.architecture]
        architecture_name = f"FFS_{args.architecture}_PIM"
        fusion_description = (
            "four-scale WaveletPIM at x4/x8/x16/x32; "
            "independent left/right fusion modules"
        )
        if args.architecture in ("multiscale-identity", "multiscale-unit-range", "polar"):
            fusion_description += (
                "; F_out = F_intensity + gate * (F_fused - F_intensity); "
                "zero-initialized outer residual gates"
            )
        if args.architecture == "multiscale-unit-range":
            dolp_normalization = "DoLP / 255; three identical channels in [0,1]"
        if args.architecture in ("polar", "dual-cost"):
            dataset_class = RGBNIRPolarPseudoDataset
            dataset_extra_args = ("rgb_aolp_dir", "nir_aolp_dir")
            manifest_writer = save_polar_manifest
            auxiliary_label = "DoLP_AoLP"
            dolp_normalization = "DoLP=PNG/255; AoLP=2*PNG/255-1"
            auxiliary_input = "two channels [DoLP in 0..1, shifted linear AoLP in -1..1]"
        if args.architecture == "dual-cost":
            architecture_name = "FFS_separate_intensity_polar_cost_volumes"
            fusion_description = (
                "independent intensity and polarization GWC+concat volumes and FFS aggregation; "
                "concatenate separately sampled geometry evidence at each GRU update"
            )
        if args.architecture in ("input-fusion", "input-pim"):
            architecture_name = (
                "FFS_shallow_DoLP_image_input_PIM" if args.architecture == "input-pim"
                else "FFS_shallow_DoLP_image_input_fusion"
            )
            interaction = (
                "encoded before 16-channel WaveletPIM and Conv decoding"
                if args.architecture == "input-pim" else "encoded before concat+Conv decoding"
            )
            fusion_description = (
                f"independent left/right shallow 16-channel CNNs; intensity and DoLP {interaction}; "
                "I_out = clamp(I + 25.5*tanh(residual), "
                "0, 255); zero-initialized residual heads; FFS feature extraction after fusion"
            )
            dolp_normalization = "DoLP / 255 in shallow CNN; FFS normalizes fused intensity once"
            auxiliary_input = "existing grayscale DoLP replicated to 3 channels; shallow CNN takes one channel"
    if args.separate_encoders:
        architecture_name += "_independent_RGB_NIR_intensity_encoders"
    if args.zero_dolp:
        architecture_name += "_zero_DoLP"
        auxiliary_input = "DoLP tensors replaced by zeros inside model during training and inference"
        dolp_normalization = "zero / 255 = zero at the shallow DoLP encoder input"
        fusion_description += "; zero DoLP control with identical trainable fusion structure"
    for name in dataset_extra_args:
        if getattr(args, name) is None:
            raise ValueError(f"--{name.replace('_', '-')} is required for this trainer")
    seed_everything(args.seed)
    metadata = read_pseudo_metadata(args.pseudo_root)
    metadata_alpha = float(metadata["alpha"])
    alpha = metadata_alpha if args.alpha is None else args.alpha
    if abs(alpha - metadata_alpha) > 1e-12:
        raise ValueError("--alpha must match pseudo metadata; labels remain on their original grid")
    calibration = load_calibration(args.calibration_file, alpha)
    verify_pseudo_geometry(metadata, calibration)
    dataset = dataset_class(
        args.rgb_dir, args.nir_dir, args.pseudo_root, args.sparse_gt_dir,
        calibration, args.max_disp,
        rgb_dolp_dir=args.rgb_dolp_dir, nir_dolp_dir=args.nir_dolp_dir,
        **{name: getattr(args, name) for name in dataset_extra_args},
    )
    train_indices, val_indices = split_indices(dataset, args)
    dataset.set_sparse_eval_indices(val_indices)
    if args.lidar_loss_weight > 0:
        dataset.set_sparse_train_indices(train_indices)
    train_sample = dataset[train_indices[0]]
    val_sample = dataset[val_indices[0]]
    if args.random_crop:
        crop = RandomStereoCrop(tuple(args.crop_size), args.crop_prob, args.crop_max_attempts)
        crop.validate_size(*calibration["size"][::-1])
        if args.crop_prob > 0.0:
            checked_crop = RandomStereoCrop(tuple(args.crop_size), 1.0, args.crop_max_attempts)(
                default_collate([train_sample]), random.Random(args.seed + 1000003),
            )
            print(
                f"Crop check: train={tuple(checked_crop['left'].shape[-2:])}, "
                f"valid_pixels={int(checked_crop['valid'].sum())}, "
                f"validation_full_frame={tuple(val_sample['left'].shape[-2:])}", flush=True,
            )
    valid_count = int(train_sample["valid"].sum())
    if args.lidar_loss_weight > 0:
        checked_sample = checked_crop if args.random_crop and args.crop_prob > 0 else default_collate([train_sample])
        _, lidar_mask = lidar_disparity_target(
            checked_sample["sparse_gt_depth"], calibration["fx"] * calibration["baseline"],
            args.max_disp, args.lidar_min_depth, args.lidar_max_depth,
        )
        if not lidar_mask.any():
            raise RuntimeError("First checked training sample/crop has no usable LiDAR points")
        priority = (
            f"local depth L1 radius={args.lidar_radius}; original pseudo losses and mask unchanged"
            if args.lidar_loss_type == "local-depth" else "LiDAR overrides pseudo at valid LiDAR points"
        )
        print(f"Training LiDAR check: pixels={int(lidar_mask.sum())}, "
              f"weight={args.lidar_loss_weight}; {priority}", flush=True)
    sparse_count = int((
        (val_sample["sparse_gt_depth"] >= args.eval_min_depth)
        & (val_sample["sparse_gt_depth"] <= args.eval_max_depth)
    ).sum())
    if valid_count == 0 or sparse_count == 0:
        raise RuntimeError(f"Data check failed: train pseudo={valid_count}, val sparse={sparse_count}")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_writer(args.output / "train.txt", dataset, train_indices)
    manifest_writer(args.output / "val.txt", dataset, val_indices)
    print(
        f"seed={args.seed}, train={len(train_indices)}, val={len(val_indices)}, "
        f"RGB={tuple(train_sample['left'].shape)}, NIR={tuple(train_sample['right'].shape)}, "
        f"RGB_{auxiliary_label}={tuple(train_sample['left_dolp'].shape)}, "
        f"NIR_{auxiliary_label}={tuple(train_sample['right_dolp'].shape)}, "
        f"pseudo_valid={valid_count}, sparse_eval_valid={sparse_count}, alpha={alpha}, "
        f"split_source={args.baseline_run or 'seeded random split'}", flush=True,
    )
    if args.check_data_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("RGB/NIR polarization fine-tuning requires a CUDA GPU")
    if not 0 <= args.gpu < torch.cuda.device_count():
        raise ValueError(f"Invalid GPU {args.gpu}; CUDA device count={torch.cuda.device_count()}")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    base_model = torch.load(args.model, map_location="cpu", weights_only=False)
    model = (
        model_class(base_model, zero_dolp=True) if args.zero_dolp
        else model_class(base_model)
    )
    if args.separate_encoders:
        if args.architecture in ("dual-cost", "input-fusion", "input-pim"):
            model.base_model.feature = SeparateRGBNIRFeatures(model.base_model.feature)
        else:
            adapter = model.base_model.feature
            adapter.primary_feature = SeparateRGBNIRFeatures(adapter.primary_feature)
    model.args.valid_iters = args.valid_iters
    model.args.max_disp = args.max_disp
    model.requires_grad_(True)
    model.to(device)
    optimizer = build_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(model.args.mixed_precision))
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices), batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    start_epoch = 0
    best_val = float("inf")
    history = []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        previous_config = checkpoint.get("run_config", {})
        previous_weight = float(previous_config.get("lidar_loss_weight", 0.0))
        if args.lidar_loss_weight > 0 and (
            previous_config.get("lidar_loss_type", "disparity") != args.lidar_loss_type
            or (args.lidar_loss_type == "local-depth" and (
                int(previous_config.get("lidar_radius", 5)) != args.lidar_radius
                or float(previous_config.get("lidar_min_disp", 0.1)) != args.lidar_min_disp
            ))
        ):
            raise ValueError("Resume must keep the same LiDAR loss type, radius and disparity floor")
        if previous_weight != args.lidar_loss_weight or (args.lidar_loss_weight > 0 and any(
            float(previous_config.get(name, default)) != getattr(args, name)
            for name, default in (("lidar_min_depth", 0.1), ("lidar_max_depth", 200.0))
        )):
            raise ValueError("Resume must keep the same LiDAR loss weight and training depth range")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"])
        best_val = float(checkpoint["best_val_depth_mae_m"])
        history = list(checkpoint.get("history", []))
        if start_epoch >= args.epochs:
            raise ValueError("--epochs must exceed the resumed checkpoint epoch")
    run_config = to_yamlable({
        **vars(args),
        "architecture": architecture_name,
        "intensity_encoders": "independent RGB/NIR weights" if args.separate_encoders else "shared RGB/NIR weights",
        "fusion": fusion_description,
        "dolp_input": auxiliary_input,
        "dolp_normalization": dolp_normalization,
        "fine_tuning": "full model including all intensity/polarization encoder and matching parameters",
        **({
            "fusion_stage": "image input, before all FFS feature/context extraction",
            "fusion_parameters": sum(p.numel() for p in model.fusion_left.parameters())
            + sum(p.numel() for p in model.fusion_right.parameters()),
            "fusion_encoders": "independent left/right shallow CNNs; no FFS DoLP encoder",
            "fusion_hidden_channels": 16,
            "fusion_interaction": (
                "WaveletPIM + 1x1 channel projection, one per view"
                if args.architecture == "input-pim" else "feature concatenation"
            ),
            "fusion_image_normalization": "intensity / 255 inside fusion CNN",
            "fusion_output": "three-channel 0..255 image with residual bounded to +/-25.5",
            "additional_losses": [f"training sparse-LiDAR {args.lidar_loss_type} loss"] if args.lidar_loss_weight > 0 else [],
        } if args.architecture in ("input-fusion", "input-pim") else {}),
        **({
            "polarization_encoders": "shared left/right weights, independent from intensity encoder",
            "context_source": "left intensity features from RGB/NIR intensity encoder(s)",
            "initial_disparity_source": "intensity cost volume",
            "motion_initialization": "pretrained intensity columns and zero polarization columns",
            "cost_volumes": "two independent GWC+concatenation volumes with separate 3D aggregation",
        } if args.architecture == "dual-cost" else {}),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "rectification_alpha": alpha,
        "fx_rectified": calibration["fx"],
        "baseline_m": calibration["baseline"],
        "loss": (
            f"pseudo sequence loss + lidar_loss_weight * sparse LiDAR {args.lidar_loss_type} loss"
            if args.lidar_loss_weight > 0 else "unchanged: initial SmoothL1 plus gamma-weighted iterative L1"
        ),
        "label": (
            "pseudo labels outside reliable LiDAR points; LiDAR overrides pseudo at training LiDAR points"
            if args.lidar_loss_weight > 0 and args.lidar_loss_type == "disparity"
            else "fixed rectified pseudo disparity and original LR-consistency mask"
        ),
        **({
            "lidar_supervision": {
                "split": "training keys only; validation LiDAR never enters the training loss",
                "projection": "rectify_sparse_left_depth: forward projection with nearest-depth z-buffer",
                "target": "rectified disparity = fx * baseline / rectified Z depth",
                "mask": "depth range, finite positive disparity < max_disp, right correspondence inside current crop",
                "pseudo_conflicts": "remove every reliable LiDAR position from pseudo supervision",
                "normalization": "independent per-term pixel means; sparse LiDAR is not diluted by pseudo density",
                "initial_prediction": "bilinear upsample prediction to LiDAR grid, convert to full-resolution pixel units",
                "validation_loss": "original pseudo sequence loss only; LiDAR supplies depth metrics",
            },
        } if args.lidar_loss_weight > 0 else {}),
        **({
            "lidar_supervision": {
                "split": "training keys only; validation supplies evaluation metrics only",
                "projection": "rectify_sparse_left_depth: forward projection with nearest-depth z-buffer",
                "target": "metric depth at each rectified LiDAR point, compared to its square neighborhood",
                "radius": args.lidar_radius, "window_size": 2 * args.lidar_radius + 1,
                "depth_prediction": "fx * baseline / clamp_min(disparity.float(), lidar_min_disp)",
                "centers": "same depth/disparity range and right correspondence checks as LiDAR disparity targets",
                "neighbors": "in current image/crop only; no zero padding; overlapping pairs counted separately",
                "normalization": "mean absolute metric depth error over all valid point-neighbor pairs",
                "iterations": "all full-resolution iterative predictions weighted by gamma**(N-i-1)",
                "pseudo_conflicts": "original pseudo mask and both loss terms unchanged; losses additive",
                "initial_prediction": "original pseudo SmoothL1 only; local LiDAR loss uses iterative predictions",
                "validation_loss": "original pseudo sequence loss only",
            },
        } if args.lidar_loss_weight > 0 and args.lidar_loss_type == "local-depth" else {}),
        "best_model_selection": "minimum validation sparse-LiDAR depth MAE",
        "training_augmentation": {
            "random_crop": args.random_crop,
            "size_hw": args.crop_size,
            "batch_probability": args.crop_prob if args.random_crop else 0.0,
            "max_attempts": args.crop_max_attempts,
            "disparity": "no rescaling; mask right correspondences outside crop",
            "validation": "full rectified frames without random cropping",
        },
    })
    (args.output / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    with (args.output / "cfg.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(to_yamlable(dict(model.args)), stream, sort_keys=False)
    print(f"Full fine-tuning parameters: {run_config['trainable_parameters']:,}", flush=True)
    for epoch in range(start_epoch, args.epochs):
        result = {"epoch": epoch + 1}
        for phase, loader in (("train", train_loader), ("val", val_loader)):
            result.update(run_phase(
                model, loader, optimizer, scaler, device, args, calibration, epoch + 1, phase,
            ))
        history.append(result)
        selection_metric = result["val_depth_mae_m"]
        improved = selection_metric < best_val
        best_val = min(best_val, selection_metric)
        checkpoint = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch + 1,
            "val_loss": result["val_loss"], "val_depth_mae_m": selection_metric,
            "best_val": best_val, "best_val_depth_mae_m": best_val,
            "history": history, "run_config": run_config,
        }
        if improved:
            torch.save(checkpoint, args.output / "best_model.pt")
            torch.save(model, args.output / "model_best_serialize.pth")
        torch.save(checkpoint, args.output / "latest.pt")
        (args.output / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
