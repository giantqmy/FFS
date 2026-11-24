"""Fine-tune FFS with separate intensity and DoLP/AoLP cost volumes.

Each modality shares its encoder between left and right images. The intensity
encoder supplies FFS context. Training defaults to synchronized 384x512 crops.
"""

from __future__ import annotations

import sys

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer


DEFAULTS = [
    "--architecture", "dual-cost",
    "--random-crop", "--crop-size", "384", "512",
    "--output", str(trainer.ROOT / "finetune_rgb_nir_dual_cost_polar_crop384x512"),
]


if __name__ == "__main__":
    trainer.main(argv=[*DEFAULTS, *sys.argv[1:]])
