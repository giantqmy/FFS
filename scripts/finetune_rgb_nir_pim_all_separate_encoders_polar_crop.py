"""Fully fine-tune four-scale polar PIM with independent RGB/NIR encoders.

Inputs combine grayscale DoLP and linear AoLP. Synchronized 384x512 random
crops are applied to stereo images, polarization channels and disparity labels.
"""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer


DEFAULTS = [
    "--architecture", "polar",
    "--separate-encoders",
    "--random-crop", "--crop-size", "384", "512",
    "--output", str(trainer.ROOT / "finetune_pim_all_separate_encoders_polar_crop384x512"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
