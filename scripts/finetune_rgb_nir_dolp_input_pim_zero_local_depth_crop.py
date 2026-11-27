"""Zero-DoLP input PIM: original disparity losses plus r=5 local LiDAR depth L1."""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer


DEFAULTS = [
    "--architecture", "input-pim", "--zero-dolp", "--separate-encoders",
    "--lidar-loss-type", "local-depth", "--lidar-loss-weight", "0.02",
    "--lidar-radius", "5", "--lidar-min-disp", "0.1",
    "--random-crop", "--crop-size", "384", "512", "--epochs", "20",
    "--output", str(trainer.ROOT / "finetune_rgb_nir_dolp_input_pim_zero_local_depth_crop384x512_20"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
