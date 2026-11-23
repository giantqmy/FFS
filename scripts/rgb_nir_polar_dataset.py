"""Dataset and manifest writer for joint grayscale DoLP/AoLP PIM training."""

from __future__ import annotations

from pathlib import Path

import torch

from core.polar_inputs import read_polar_png, rectify_polar_inputs
from finetune_rgb_nir_pseudo_disp import RGBNIRPseudoDisparityDataset


def index_polar_files(directory: Path, suffixes: tuple[str, ...]) -> dict[str, Path]:
    indexed = {}
    for suffix in suffixes:
        for path in directory.glob(f"*{suffix}"):
            key = path.name[:-len(suffix)]
            if key in indexed:
                raise ValueError(f"Duplicate polarization files for {key}: {indexed[key]} / {path}")
            indexed[key] = path
    return indexed


class RGBNIRPolarPseudoDataset(RGBNIRPseudoDisparityDataset):
    def __init__(
        self, *args, rgb_dolp_dir: Path, nir_dolp_dir: Path,
        rgb_aolp_dir: Path, nir_aolp_dir: Path, **kwargs,
    ):
        super().__init__(*args, **kwargs)
        indices = [
            index_polar_files(rgb_dolp_dir, ("_dolp_rgb.png", "_dolp_color_rgb.png")),
            index_polar_files(nir_dolp_dir, ("_dolp_nir.png",)),
            index_polar_files(rgb_aolp_dir, ("_aolp_rgb.png",)),
            index_polar_files(nir_aolp_dir, ("_aolp_nir.png",)),
        ]
        missing = []
        self.polar_paths = []
        for sample in self.samples:
            key = sample[-1]
            absent = [label for label, indexed in zip(
                ("RGB DoLP", "NIR DoLP", "RGB AoLP", "NIR AoLP"), indices,
            ) if key not in indexed]
            if absent:
                missing.append(f"{key}: {', '.join(absent)}")
            else:
                self.polar_paths.append(tuple(indexed[key] for indexed in indices))
        if missing:
            raise FileNotFoundError(f"Missing polarization files for {len(missing)} samples: {missing[:5]}")
        print(f"DoLP+AoLP: {len(self.polar_paths)} complete four-file matches", flush=True)

    def __getitem__(self, index: int) -> dict:
        sample = super().__getitem__(index)
        rgb_dolp, nir_dolp, rgb_aolp, nir_aolp = self.polar_paths[index]
        for side, dolp_path, aolp_path in (
            ("left", rgb_dolp, rgb_aolp), ("right", nir_dolp, nir_aolp),
        ):
            polar = rectify_polar_inputs(
                read_polar_png(dolp_path), read_polar_png(aolp_path), self.calibration, side,
            )
            sample[f"{side}_dolp"] = torch.from_numpy(polar.transpose(2, 0, 1).copy())
        return sample


def save_polar_manifest(path: Path, dataset: RGBNIRPolarPseudoDataset, indices: list[int]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(
            "# key\trgb\tnir\trgb_dolp\tnir_dolp\trgb_aolp\tnir_aolp\t"
            "disparity\tmask\tsparse_gt_depth\n"
        )
        for index in indices:
            rgb, nir, disparity, mask, sparse_gt, key = dataset.samples[index]
            paths = (rgb, nir, *dataset.polar_paths[index], disparity, mask, sparse_gt)
            stream.write(f"{key}\t" + "\t".join(str(item.resolve()) for item in paths) + "\n")
