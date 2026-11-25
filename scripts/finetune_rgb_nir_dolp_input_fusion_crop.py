"""Test shallow image-level DoLP fusion before independent RGB/NIR FFS encoders.

Reuse the DoLP-PIM trainer's data, synchronized crops and disparity-only loss.
Default to 20 epochs and 384x512 crops; all settings accept CLI overrides.
"""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer


DEFAULTS = [
    "--architecture", "input-fusion",
    "--separate-encoders",
    "--random-crop", "--crop-size", "384", "512",
    "--epochs", "20",
    "--output", str(trainer.ROOT / "finetune_rgb_nir_dolp_input_fusion_crop384x512_20"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
