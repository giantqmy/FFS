"""Fine-tune dual-cost FFS with independent RGB/NIR encoders.

DoLP/AoLP still uses one shared left/right polarization encoder. Training uses
synchronized random crops, defaulting to 384x512 pixels.
"""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer


DEFAULTS = [
    "--architecture", "dual-cost",
    "--separate-encoders",
    "--random-crop", "--crop-size", "384", "512",
    "--output", str(
        trainer.ROOT / "finetune_rgb_nir_dual_cost_polar_separate_encoders_crop384x512"
    ),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
