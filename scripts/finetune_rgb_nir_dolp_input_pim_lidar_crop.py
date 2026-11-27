"""Fine-tune RGB/NIR input-PIM with real DoLP and sparse LiDAR disparity loss."""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer


DEFAULTS = [
    "--architecture", "input-pim", "--separate-encoders",
    "--lidar-loss-weight", "1.0", "--lidar-loss-type", "disparity",
    "--random-crop", "--crop-size", "384", "512", "--epochs", "20",
    "--output", str(trainer.ROOT / "finetune_rgb_nir_dolp_input_pim_lidar_crop384x512_20"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
