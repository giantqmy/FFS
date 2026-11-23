"""Ablate four-scale PIM with intensity-primary and DoLP-residual fusion."""

from __future__ import annotations

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer
from core.pim_ffs_multiscale import FastFoundationStereoPIMMultiScaleIntensityResidual


if __name__ == "__main__":
    trainer.DEFAULT_OUTPUT = (
        trainer.ROOT / "finetune_rgb_nir_pim_dolp_multiscale_intensity_residual"
    )
    trainer.main(
        model_class=FastFoundationStereoPIMMultiScaleIntensityResidual,
        architecture_name=(
            "FFS_four_scale_identity_gate_intensity_primary_DoLP_projected_residual"
        ),
        fusion_description=(
            "per scale, WaveletPIM returns intensity and DoLP features; "
            "fused=PIM_intensity+Conv1x1(PIM_DoLP), then a zero-initialized "
            "scale gate interpolates from original FFS intensity features"
        ),
    )
