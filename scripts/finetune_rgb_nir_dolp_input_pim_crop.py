"""Decode shallow DoLP-PIM features into images before independent FFS encoders.

Use the original disparity-only loss, 384x512 synchronized crops and 20 epochs.
The separate plain-convolution input-fusion experiment remains available.
"""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer


DEFAULTS = [
    "--architecture", "input-pim",
    "--separate-encoders",
    "--random-crop", "--crop-size", "384", "512",
    "--epochs", "20",
    "--output", str(trainer.ROOT / "finetune_rgb_nir_dolp_input_pim_crop384x512_20"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
