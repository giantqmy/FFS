"""Fine-tune intensity-only FFS with independent RGB/NIR feature encoders.

There is no polarization input or feature-fusion module. Training uses
synchronized random crops, defaulting to 384x512 pixels.
"""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp as trainer


DEFAULTS = [
    "--separate-encoders",
    "--random-crop", "--crop-size", "384", "512",
    "--output", str(trainer.ROOT / "finetune_rgb_nir_separate_encoders_crop384x512"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
