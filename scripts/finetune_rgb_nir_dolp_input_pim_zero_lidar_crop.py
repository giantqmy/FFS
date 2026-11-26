"""Zero-DoLP front-end PIM with pseudo disparity plus training-split LiDAR loss."""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer


DEFAULTS = [
    "--architecture", "input-pim", "--zero-dolp", "--separate-encoders",
    "--lidar-loss-weight", "1.0",
    "--random-crop", "--crop-size", "384", "512", "--epochs", "20",
    "--output", str(trainer.ROOT / "finetune_rgb_nir_dolp_input_pim_zero_lidar_crop384x512_20"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
