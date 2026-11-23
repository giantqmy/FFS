"""Ablate DoLP /255 normalization with four-scale identity-initialized PIM."""

from __future__ import annotations

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer
from core.pim_ffs_multiscale import FastFoundationStereoPIMMultiScaleIdentityUnitRange


if __name__ == "__main__":
    trainer.DEFAULT_OUTPUT = (
        trainer.ROOT / "finetune_pim_dolp_multiscale_identity_unit_range"
    )
    trainer.main(
        model_class=FastFoundationStereoPIMMultiScaleIdentityUnitRange,
        architecture_name=(
            "FFS_wavelet_PIM_x4_x8_x16_x32_identity_init_DoLP_unit_range"
        ),
        fusion_description=(
            "four-scale WaveletPIM with two enhanced streams concatenated then "
            "projected by Conv1x1; outer residual gates initialized to zero"
        ),
        dolp_normalization=(
            "DoLP / 255 only; three identical channels in [0,1]; "
            "no ImageNet mean/std; intensity normalization unchanged"
        ),
    )
