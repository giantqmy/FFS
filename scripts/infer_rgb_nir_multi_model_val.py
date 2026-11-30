"""Compare FFS checkpoints with pseudo-disparity and sparse-LiDAR metrics."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT))

from inference_timing import CudaForwardTimer

from core.pim_ffs import FastFoundationStereoPIM  # noqa: E402
from core.dual_cost_ffs import FastFoundationStereoDualCost  # noqa: E402
from core.input_fusion_ffs import FastFoundationStereoInputFusion, FastFoundationStereoInputPIM  # noqa: E402
from core.rgb_nir_separate_features import SeparateRGBNIRFeatures, separate_rgb_nir_features  # noqa: E402
from core.polar_pim_ffs import FastFoundationStereoPolarPIM  # noqa: E402
from core.polar_inputs import read_polar_png  # noqa: E402
from core.pim_ffs_multiscale import (  # noqa: E402
    FastFoundationStereoPIMMultiScale,
    FastFoundationStereoPIMMultiScaleIdentity,
    FastFoundationStereoPIMMultiScaleIdentityUnitRange,
)
from infer_rgb_nir_pseudo_val import (  # noqa: E402
    add_title,
    colorize,
    disparity_metrics,
    infer_pair,
    read_manifest,
    to_rgb_uint8,
)
from run_demo_rectified import (  # noqa: E402
    load_calibration,
    rectify_pair,
    scaled_rectified_intrinsics,
)
from finetune_rgb_nir_pseudo_disp import (  # noqa: E402
    load_calibration as load_sparse_calibration,
    rectify_sparse_left_depth,
    sparse_depth_metrics,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--net", nargs=2, action="append", required=True,
        metavar=("NAME", "CHECKPOINT"),
        help="Model display name and best_model.pt; repeat for each model",
    )
    parser.add_argument(
        "--val-manifest", type=Path,
        help="Shared validation val.txt; otherwise each checkpoint's val.txt is used",
    )
    parser.add_argument(
        "--val-manifest-for", nargs=2, action="append",
        metavar=("NAME", "PATH"),
        help="Validation manifest for one named --net; repeat to assign manifests per model",
    )
    parser.add_argument(
        "--base-model", type=Path,
        default=ROOT / "weights/23-36-37/model_best_bp2_serialize.pth",
    )
    parser.add_argument(
        "--calibration-file", type=Path,
        default=ROOT / "demo_data/rgb_nir_stereo_calibration.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output_multi_model_val")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--valid-iters", type=int, help="Override every checkpoint setting")
    parser.add_argument("--max-disp", type=int, help="Override every checkpoint setting")
    parser.add_argument("--alpha", type=float, help="Override rectification alpha")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--sparse-gt-dir", type=Path,
        help="Override manifest LiDAR paths with KEY_depth_gt_sparse_u16.png in this directory",
    )
    parser.add_argument("--eval-min-depth", type=float, default=0.1)
    parser.add_argument("--eval-max-depth", type=float, default=200.0)
    parser.add_argument(
        "--reuse-predictions", action="store_true",
        help="Evaluate existing disparity_npy files without loading models or using CUDA",
    )
    parser.add_argument("--benchmark-warmup", type=int, default=10,
                        help="Untimed forwards for each model/input shape before timing (default: 10)")
    parser.add_argument("--benchmark-repeats", type=int, default=1,
                        help="Timed forwards per validation image (default: 1); metrics use the final prediction")
    parser.add_argument("--no-previews", action="store_true",
                        help="Skip comparison preview PNGs; predictions, metrics and timings are still saved")
    args = parser.parse_args(argv)
    if args.benchmark_warmup < 0 or args.benchmark_repeats < 1:
        parser.error("Require benchmark-warmup >= 0 and benchmark-repeats >= 1")
    if args.valid_iters is not None and args.valid_iters < 1:
        parser.error("--valid-iters must be >= 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not 0.0 < args.eval_min_depth < args.eval_max_depth:
        parser.error("Require 0 < --eval-min-depth < --eval-max-depth")
    names = [name for name, _ in args.net]
    if len(set(names)) != len(names):
        parser.error("Every --net NAME must be unique")
    manifest_names = [name for name, _ in (args.val_manifest_for or [])]
    if len(set(manifest_names)) != len(manifest_names):
        parser.error("Use --val-manifest-for at most once per model name")
    return args


def safe_name(name: str) -> str:
    value = re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE).strip("._")
    if not value:
        raise ValueError(f"Model name has no filesystem-safe characters: {name!r}")
    return value


def inspect_checkpoint(path: Path, args: argparse.Namespace) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"Expected training checkpoint containing a 'model' state dict: {path}")
    config = checkpoint.get("run_config", {})
    state_dict = checkpoint["model"]
    is_dual_cost = "dual_cost_volume" in state_dict
    is_input_fusion = "input_fusion_dolp" in state_dict
    is_input_pim = "input_fusion_pim" in state_dict
    zero_dolp = "input_pim_zero_dolp" in state_dict
    # is_pim is the legacy flag for models requiring DoLP manifest/input fields.
    is_pim = is_dual_cost or is_input_fusion or any(
        key.startswith("base_model.feature.fusion_") for key in state_dict
    )
    is_multiscale_pim = any(
        key.startswith("base_model.feature.fusion_left.0.") for key in state_dict
    )
    is_identity_multiscale_pim = "base_model.feature.residual_scale" in state_dict
    if is_input_pim:
        model_type = "input-pim-zero-dolp" if zero_dolp else "input-pim"
    elif is_input_fusion:
        model_type = "input-fusion"
    else:
        model_type = "dual-cost" if is_dual_cost else ("PIM" if is_pim else "intensity-only")
    info = {
        "is_pim": is_pim,
        "is_dual_cost": is_dual_cost,
        "is_input_fusion": is_input_fusion,
        "is_input_pim": is_input_pim,
        "zero_dolp": zero_dolp,
        "model_type": model_type,
        "separate_rgb_nir": any(
            key.startswith("feature.rgb_feature.")
            or key.startswith("base_model.feature.rgb_feature.")
            for key in state_dict
        ),
        "separate_pim_rgb_nir": any(
            key.startswith("base_model.feature.primary_feature.rgb_feature.") for key in state_dict
        ),
        "is_unit_range_pim": "base_model.feature.dolp_unit_range" in state_dict,
        "is_polar_pim": is_dual_cost or "base_model.feature.polar_two_channel" in state_dict,
        "is_multiscale_pim": is_multiscale_pim,
        "is_identity_multiscale_pim": is_identity_multiscale_pim,
        "valid_iters": int(
            args.valid_iters if args.valid_iters is not None else config.get("valid_iters", 22)
        ),
        "max_disp": int(
            args.max_disp if args.max_disp is not None else config.get("max_disp", 192)
        ),
        "alpha": float(
            args.alpha if args.alpha is not None else config.get("rectification_alpha", 0.0)
        ),
    }
    del checkpoint
    return info


def load_model(info: dict, checkpoint_path: Path, base_model_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = torch.load(base_model_path, map_location="cpu", weights_only=False)
    if info.get("is_input_fusion", False):
        model_class = (
            FastFoundationStereoInputPIM if info.get("is_input_pim", False)
            else FastFoundationStereoInputFusion
        )
        model = (
            model_class(model, zero_dolp=True) if info.get("zero_dolp", False)
            else model_class(model)
        )
        if info["separate_rgb_nir"]:
            model.base_model.feature = SeparateRGBNIRFeatures(model.base_model.feature)
    elif info.get("is_dual_cost", False):
        model = FastFoundationStereoDualCost(model)
        if info["separate_rgb_nir"]:
            model.base_model.feature = SeparateRGBNIRFeatures(model.base_model.feature)
    elif info["separate_rgb_nir"]:
        model = separate_rgb_nir_features(model)
    elif info["is_polar_pim"]:
        model = FastFoundationStereoPolarPIM(model)
    elif info["is_unit_range_pim"]:
        model = FastFoundationStereoPIMMultiScaleIdentityUnitRange(model)
    elif info["is_identity_multiscale_pim"]:
        model = FastFoundationStereoPIMMultiScaleIdentity(model)
    elif info["is_multiscale_pim"]:
        model = FastFoundationStereoPIMMultiScale(model)
    elif info["is_pim"]:
        model = FastFoundationStereoPIM(model)
    if info.get("separate_pim_rgb_nir", False):
        adapter = model.base_model.feature
        adapter.primary_feature = SeparateRGBNIRFeatures(adapter.primary_feature)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.args.valid_iters = info["valid_iters"]
    model.args.max_disp = info["max_disp"]
    return model.to(device).eval()


def read_target(sample: dict, max_disp: int) -> tuple[np.ndarray, np.ndarray]:
    target = np.load(sample["disparity"], allow_pickle=False).astype(np.float32)
    mask_image = cv2.imread(str(sample["mask"]), cv2.IMREAD_UNCHANGED)
    if mask_image is None:
        raise ValueError(f"Cannot read pseudo-label mask: {sample['mask']}")
    if target.shape != mask_image.shape:
        raise ValueError(
            f"Pseudo disparity/mask shape mismatch for {sample['key']}: "
            f"{target.shape} vs {mask_image.shape}"
        )
    valid = (
        (mask_image > 0) & np.isfinite(target)
        & (target > 0.0) & (target < max_disp)
    )
    return target, valid


def metric_record(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict:
    evaluation_mask = valid & np.isfinite(prediction)
    metrics = disparity_metrics(prediction, target, evaluation_mask)
    count = metrics["valid_pixels"]
    if count:
        errors = np.abs(
            prediction[evaluation_mask].astype(np.float64)
            - target[evaluation_mask].astype(np.float64)
        )
        d1_count = int(
            ((errors > 3.0) & (errors > 0.05 * np.abs(target[evaluation_mask]))).sum()
        )
    else:
        d1_count = 0
    return {
        "valid_pixels": count,
        "epe_px": metrics["abs_error_sum"] / count if count else None,
        "d1": d1_count / count if count else None,
        "bad1": metrics["bad1_count"] / count if count else None,
        "bad3": metrics["bad3_count"] / count if count else None,
        "_abs_error_sum": metrics["abs_error_sum"],
        "_d1_count": d1_count,
        "_bad1_count": metrics["bad1_count"],
        "_bad3_count": metrics["bad3_count"],
    }


def attach_sparse_paths(samples: list[dict], manifest: Path, directory: Path | None) -> None:
    paths = {}
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.strip().split("\t")
        if fields[0] in paths:
            raise ValueError(f"Duplicate validation key: {fields[0]}")
        paths[fields[0]] = Path(fields[-1]) if len(fields) in (6, 8, 10) else None
    for sample in samples:
        key = str(sample["key"])
        path = directory / f"{key}_depth_gt_sparse_u16.png" if directory else paths[key]
        if path is None:
            raise ValueError(f"No sparse LiDAR path for {key}; pass --sparse-gt-dir")
        if not path.is_file():
            raise FileNotFoundError(f"Missing sparse LiDAR for {key}: {path}; use --sparse-gt-dir to override")
        sample["sparse_gt_depth"] = path


def read_sparse_depth(sample: dict, calibration: dict) -> np.ndarray:
    path = sample["sparse_gt_depth"]
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    width, height = calibration["size"]
    if image is None or image.dtype != np.uint16 or image.shape != (height, width):
        raise ValueError(f"Sparse GT must be uint16 {width}x{height}: {path}")
    return rectify_sparse_left_depth(image.astype(np.float32) / 256.0, calibration)


def summarize_depth(totals: dict) -> dict:
    count = totals["count"]
    if not count:
        raise RuntimeError("Validation produced no valid sparse-LiDAR depth pixels")
    result = {
        "val_depth_mae_m": totals["abs_sum"] / count,
        "val_depth_rmse_m": (totals["sq_sum"] / count) ** 0.5,
        "val_sparse_gt_pixels": count,
    }
    for name in ("delta1", "delta2", "delta3"):
        result[f"val_{name}"] = totals[name] / count
    for name in ("invalid_disp", "clipped_disp"):
        result[f"val_{name}_pixels"] = totals[name]
        result[f"val_{name}_rate"] = totals[name] / count
    return result


def load_model_validation_samples(
    nets: list[dict], args: argparse.Namespace,
) -> list[dict]:
    overrides = dict(args.val_manifest_for or [])
    names = {net["name"] for net in nets}
    unknown = set(overrides) - names
    if unknown:
        raise ValueError(f"--val-manifest-for names do not match --net: {sorted(unknown)}")

    for net in nets:
        explicit = net["name"] in overrides
        sibling_manifest = net["path"].parent / "val.txt"
        candidates = [Path(overrides[net["name"]])] if explicit else []
        if not explicit and args.val_manifest is not None:
            candidates.append(args.val_manifest)
        if not explicit and sibling_manifest not in candidates:
            candidates.append(sibling_manifest)

        errors = []
        for manifest in candidates:
            try:
                model_samples = read_manifest(manifest)
                if args.limit is not None:
                    model_samples = model_samples[:args.limit]
                if net["is_pim"] and "rgb_dolp" not in model_samples[0]:
                    raise ValueError("DoLP checkpoints require an 8- or 10-field manifest")
                if net["is_polar_pim"] and "rgb_aolp" not in model_samples[0]:
                    raise ValueError("DoLP+AoLP checkpoints require a 10-field manifest")
                attach_sparse_paths(model_samples, manifest, args.sparse_gt_dir)
                net["manifest"] = manifest
                net["samples"] = model_samples
                break
            except (FileNotFoundError, RuntimeError, ValueError, KeyError) as error:
                errors.append(f"{manifest}: {error}")
                if explicit:
                    break
        if "samples" not in net:
            detail = "\n  ".join(errors)
            raise ValueError(
                f"No compatible validation manifest found for model {net['name']!r}. "
                f"Use --val-manifest-for {net['name']} PATH.\n  {detail}"
            )
        if args.val_manifest is not None and net["manifest"] != args.val_manifest:
            logging.info(
                "%s: using model-specific manifest %s because the shared manifest "
                "does not match this checkpoint",
                net["name"], net["manifest"],
            )

    reference = nets[0]["samples"]
    reference_keys = [str(sample["key"]) for sample in reference]
    if len(reference_keys) != len(set(reference_keys)):
        raise ValueError("Validation manifests must have unique sample keys")
    shared_fields = ("rgb", "nir", "disparity", "mask", "sparse_gt_depth")
    for net in nets[1:]:
        by_key = {str(sample["key"]): sample for sample in net["samples"]}
        if set(by_key) != set(reference_keys):
            missing = sorted(set(reference_keys) - set(by_key))
            extra = sorted(set(by_key) - set(reference_keys))
            raise ValueError(
                f"Validation keys for {net['name']!r} differ from {nets[0]['name']!r}; "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        aligned = [by_key[key] for key in reference_keys]
        for reference_sample, model_sample in zip(reference, aligned):
            for field in shared_fields:
                if Path(reference_sample[field]).resolve() != Path(model_sample[field]).resolve():
                    raise ValueError(
                        f"Validation {field} differs for key {reference_sample['key']!r} "
                        f"between {nets[0]['name']!r} and {net['name']!r}"
                    )
        net["samples"] = aligned
    return reference


def main() -> None:
    args = parse_args()
    if not args.reuse_predictions and not torch.cuda.is_available():
        raise RuntimeError("Multi-model inference requires a CUDA GPU")
    if not args.reuse_predictions and (args.gpu < 0 or args.gpu >= torch.cuda.device_count()):
        raise ValueError(f"Invalid GPU {args.gpu}; CUDA device count={torch.cuda.device_count()}")
    if not args.reuse_predictions and not args.base_model.is_file():
        raise FileNotFoundError(f"Base model not found: {args.base_model}")

    nets = []
    used_slugs = set()
    for name, checkpoint_text in args.net:
        slug = safe_name(name)
        if slug.casefold() in used_slugs:
            raise ValueError(f"Model names map to the same output directory: {slug}")
        used_slugs.add(slug.casefold())
        nets.append({"name": name, "slug": slug, "path": Path(checkpoint_text)})

    for net in nets:
        net.update(inspect_checkpoint(net["path"], args))
    samples = load_model_validation_samples(nets, args)
    manifest = nets[0]["manifest"]
    alphas = {round(net["alpha"], 12) for net in nets}
    if len(alphas) != 1:
        details = ", ".join(f"{net['name']}={net['alpha']}" for net in nets)
        raise ValueError(f"Models use different rectification alpha values: {details}; pass --alpha")
    comparison_max_disp = args.max_disp or max(net["max_disp"] for net in nets)
    calibration = load_calibration(args.calibration_file, alpha_override=nets[0]["alpha"])
    sparse_calibration = load_sparse_calibration(args.calibration_file, nets[0]["alpha"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = args.output_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for net in nets:
        root = args.output_dir / "predictions" / net["slug"]
        net["output"] = root
        for child in ("disparity_npy", "depth_npy", "valid_mask"):
            (root / child).mkdir(parents=True, exist_ok=True)

    if not args.reuse_predictions:
        torch.cuda.set_device(args.gpu)
    device = torch.device("cpu" if args.reuse_predictions else f"cuda:{args.gpu}")
    summaries = {}
    for model_index, net in enumerate(nets, 1):
        logging.info(
            "Loading model %d/%d: %s (%s)", model_index, len(nets), net["name"],
            net["model_type"],
        )
        model = None if args.reuse_predictions else load_model(net, net["path"], args.base_model, device)
        timer = None if args.reuse_predictions else CudaForwardTimer(
            device, warmup=args.benchmark_warmup, repeats=args.benchmark_repeats,
        )
        if timer is not None:
            logging.info("%s: GPU timing enabled, iters=%d, warmup=%d per shape, repeats=%d",
                         net["name"], net["valid_iters"], args.benchmark_warmup, args.benchmark_repeats)
        totals = {
            "valid_pixels": 0, "abs_error_sum": 0.0, "d1_count": 0,
            "bad1_count": 0, "bad3_count": 0,
        }
        depth_totals = {
            "count": 0, "abs_sum": 0.0, "sq_sum": 0.0,
            "delta1": 0, "delta2": 0, "delta3": 0,
            "invalid_disp": 0, "clipped_disp": 0,
        }
        frames = []
        for sample_index, sample in enumerate(net["samples"], 1):
            comparison_sample = samples[sample_index - 1]
            key = str(sample["key"])
            prediction_path = net["output"] / "disparity_npy" / f"{key}_disp_px.npy"
            if args.reuse_predictions:
                prediction = np.load(prediction_path, allow_pickle=False).astype(np.float32)
            else:
                left_raw = imageio.imread(sample["rgb"])
                right_raw = imageio.imread(sample["nir"])
                if net["is_pim"]:
                    left_dolp = cv2.imread(str(sample["rgb_dolp"]), cv2.IMREAD_GRAYSCALE)
                    right_dolp = cv2.imread(str(sample["nir_dolp"]), cv2.IMREAD_GRAYSCALE)
                else:
                    left_dolp = right_dolp = None
                if net["is_polar_pim"]:
                    left_dolp = read_polar_png(sample["rgb_dolp"])
                    right_dolp = read_polar_png(sample["nir_dolp"])
                    left_aolp = read_polar_png(sample["rgb_aolp"])
                    right_aolp = read_polar_png(sample["nir_aolp"])
                else:
                    left_aolp = right_aolp = None
                _, _, prediction, prediction_valid = infer_pair(
                    model, left_raw, right_raw, calibration, device, net["valid_iters"],
                    left_dolp, right_dolp,
                    left_aolp, right_aolp,
                    forward_runner=timer,
                )
            target, target_valid = read_target(comparison_sample, comparison_max_disp)
            if prediction.shape != target.shape:
                raise ValueError(
                    f"Prediction/target shape mismatch for {net['name']}/{key}: "
                    f"{prediction.shape} vs {target.shape}"
                )
            record = metric_record(prediction, target, target_valid)
            totals["valid_pixels"] += record["valid_pixels"]
            totals["abs_error_sum"] += record.pop("_abs_error_sum")
            totals["d1_count"] += record.pop("_d1_count")
            totals["bad1_count"] += record.pop("_bad1_count")
            totals["bad3_count"] += record.pop("_bad3_count")
            sparse_gt = read_sparse_depth(comparison_sample, sparse_calibration)
            if prediction.shape != sparse_gt.shape:
                raise ValueError(f"Prediction/sparse GT shape mismatch for {key}")
            depth_metrics = sparse_depth_metrics(
                torch.from_numpy(prediction), torch.from_numpy(sparse_gt),
                sparse_calibration["fx"] * sparse_calibration["baseline"],
                args.eval_min_depth, args.eval_max_depth,
            )
            for name in depth_totals:
                depth_totals[name] += depth_metrics[name]
            if depth_metrics["count"]:
                record.update(summarize_depth(depth_metrics))
            else:
                record.update({"val_sparse_gt_pixels": 0, "val_depth_mae_m": None,
                               "val_depth_rmse_m": None, "val_delta1": None,
                               "val_delta2": None, "val_delta3": None})
            if timer is not None:
                timing = timer.records[-1]
                record["gpu_forward_ms"] = float(np.mean(timing["gpu_forward_ms"]))
                record["host_forward_ms"] = float(np.mean(timing["host_forward_ms"]))
                record["gpu_forward_measurements_ms"] = timing["gpu_forward_ms"]
                record["input_shapes"] = timing["input_shapes"]
            frames.append({"key": key, **record})

            if not args.reuse_predictions:
                np.save(prediction_path, prediction)
                imageio.imwrite(
                    net["output"] / "valid_mask" / f"{key}_valid.png",
                    prediction_valid.astype(np.uint8) * 255,
                )
                k_rect = scaled_rectified_intrinsics(
                    calibration["P1"], calibration["size"], prediction.shape[::-1]
                )
                depth = np.zeros_like(prediction, dtype=np.float32)
                depth[prediction_valid] = (
                    float(k_rect[0, 0]) * float(calibration["baseline_m"])
                    / prediction[prediction_valid]
                )
                np.save(net["output"] / "depth_npy" / f"{key}_depth_m.npy", depth)
            if sample_index == 1 or sample_index == len(samples) or sample_index % 20 == 0:
                logging.info("%s: %d/%d", net["name"], sample_index, len(samples))

        speed = timer.summary() if timer is not None else {
            "status": "not_measured", "reason": "--reuse-predictions does not run the model",
        }
        if timer is not None:
            speed["valid_iters"] = net["valid_iters"]
            speed["max_disp"] = net["max_disp"]
            speed["model_mixed_precision"] = bool(model.args.mixed_precision)
            logging.info("%s GPU forward: mean=%.3f ms, p50=%.3f ms, p90=%.3f ms, FPS=%.2f (%d forwards)",
                         net["name"], speed["gpu_mean_ms"], speed["gpu_median_ms"], speed["gpu_p90_ms"],
                         speed["gpu_forward_fps"], speed["timed_forwards"])
        count = totals["valid_pixels"]
        summaries[net["name"]] = {
            "checkpoint": str(net["path"]),
            "model_type": net["model_type"],
            "valid_iters": net["valid_iters"],
            "max_disp": net["max_disp"],
            "valid_pixels": count,
            "epe_px": totals["abs_error_sum"] / count if count else None,
            "d1": totals["d1_count"] / count if count else None,
            "bad1": totals["bad1_count"] / count if count else None,
            "bad3": totals["bad3_count"] / count if count else None,
            "frames": frames,
            "inference_speed": speed,
            **summarize_depth(depth_totals),
        }
        logging.info(
            "%s pseudo-disparity metrics: EPE=%.4f px, D1=%.2f%% over %d pixels",
            net["name"],
            totals["abs_error_sum"] / count if count else float("nan"),
            100.0 * totals["d1_count"] / count if count else float("nan"),
            count,
        )
        logging.info("%s sparse-LiDAR metrics: %s", net["name"], json.dumps(summarize_depth(depth_totals)))
        del model
        gc.collect()
        if not args.reuse_predictions:
            torch.cuda.empty_cache()

    if not args.reuse_predictions and not args.no_previews:
        logging.info("Generating %d comparison previews", len(samples))
    for sample_index, sample in enumerate([] if args.reuse_predictions or args.no_previews else samples, 1):
        key = str(sample["key"])
        left_raw = imageio.imread(sample["rgb"])
        right_raw = imageio.imread(sample["nir"])
        left, right, _ = rectify_pair(left_raw, right_raw, calibration)
        target, target_valid = read_target(sample, comparison_max_disp)
        predictions = []
        all_values = [target[target_valid]]
        for net in nets:
            prediction = np.load(
                net["output"] / "disparity_npy" / f"{key}_disp_px.npy",
                allow_pickle=False,
            )
            valid_image = cv2.imread(
                str(net["output"] / "valid_mask" / f"{key}_valid.png"),
                cv2.IMREAD_GRAYSCALE,
            )
            valid = valid_image > 0
            predictions.append((net, prediction, valid))
            all_values.append(prediction[valid])
        nonempty = [values for values in all_values if values.size]
        if nonempty:
            low, high = np.percentile(np.concatenate(nonempty), [1.0, 99.0])
            if high <= low:
                high = low + 1.0
        else:
            low, high = 0.0, 1.0
        panels = [
            add_title(to_rgb_uint8(left), "RECTIFIED RGB"),
            add_title(to_rgb_uint8(right), "RECTIFIED NIR"),
            add_title(colorize(target, target_valid, float(low), float(high)), "PSEUDO GT"),
        ]
        for net, prediction, valid in predictions:
            panels.append(
                add_title(
                    colorize(prediction, valid, float(low), float(high)),
                    f"{net['name']} ({net['model_type']})",
                )
            )
        imageio.imwrite(
            preview_dir / f"{key}_multi_model_comparison.png",
            np.concatenate(panels, axis=1),
        )
        if sample_index == 1 or sample_index == len(samples) or sample_index % 20 == 0:
            logging.info("preview: %d/%d", sample_index, len(samples))

    output_summary = {
        "val_manifest": str(manifest),
        "val_manifests": {net["name"]: str(net["manifest"]) for net in nets},
        "base_model": str(args.base_model),
        "calibration_file": str(args.calibration_file),
        "rectification_alpha": calibration["alpha"],
        "samples": len(samples),
        "eval_min_depth": args.eval_min_depth,
        "eval_max_depth": args.eval_max_depth,
        "disparity_evaluation": {
            "epe_px": "mean absolute disparity error over valid pseudo-label pixels",
            "d1": "fraction with absolute error > 3 px and > 5% of ground-truth disparity",
        },
        "depth_evaluation": "training sparse_depth_metrics; all valid LiDAR points; no pseudo/prediction-mask filtering",
        "sparse_gt_dir": str(args.sparse_gt_dir) if args.sparse_gt_dir else None,
        "reuse_predictions": args.reuse_predictions,
        "panel_order": ["RECTIFIED RGB", "RECTIFIED NIR", "PSEUDO GT"]
        + [net["name"] for net in nets],
        "models": summaries,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(output_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output_dir / "inference_speed.json").write_text(
        json.dumps({name: summary["inference_speed"] for name, summary in summaries.items()},
                   indent=2, ensure_ascii=False), encoding="utf-8",
    )
    logging.info("Speed report: %s", args.output_dir / "inference_speed.json")
    logging.info("Complete: %s", args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
