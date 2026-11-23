"""Train four-scale DoLP-PIM with an identity-preserving initialization."""

from __future__ import annotations

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer
from core.pim_ffs_multiscale import FastFoundationStereoPIMMultiScaleIdentity


if __name__ == "__main__":
    trainer.DEFAULT_OUTPUT = trainer.ROOT / "finetune_rgb_nir_pim_dolp_multiscale_identity"
    trainer.main(
        model_class=FastFoundationStereoPIMMultiScaleIdentity,
        architecture_name=(
            "FFS_shared_S0_encoder_plus_independent_DoLP_encoders_"
            "wavelet_PIM_x4_x8_x16_x32_identity_init"
        ),
        fusion_description=(
            "four-scale wavelet-PIM at x4/x8/x16/x32 with per-scale "
            "zero-initialized residual gates; initial feature output equals FFS intensity features"
        ),
    )
