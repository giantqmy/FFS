"""Fine-tune RGB/NIR FFS without polarization using pseudo and LiDAR disparity losses."""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp as trainer


DEFAULTS = [
    "--separate-encoders", "--lidar-loss-weight", "1.0",
    "--random-crop", "--crop-size", "384", "512", "--epochs", "20",
    "--output", str(trainer.ROOT / "finetune_rgb_nir_lidar_disp_crop384x512_20"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
