"""Fully fine-tune four-scale outer-residual PIM with independent RGB/NIR encoders.

Training uses synchronized random crops, defaulting to 384x512 pixels.
Validation uses full rectified frames and sparse LiDAR depth metrics.
"""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer


DEFAULTS = [
    "--architecture", "multiscale-identity",
    "--separate-encoders",
    "--random-crop", "--crop-size", "384", "512",
    "--output", str(trainer.ROOT / "finetune_pim_all_separate_encoders_crop384x512"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
