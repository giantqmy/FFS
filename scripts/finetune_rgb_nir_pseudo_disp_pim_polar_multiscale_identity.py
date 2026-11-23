"""Fine-tune four-scale PIM with joint [DoLP, linear AoLP] feature encoding."""

from __future__ import annotations

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer
from core.polar_pim_ffs import FastFoundationStereoPolarPIM
from rgb_nir_polar_dataset import RGBNIRPolarPseudoDataset, save_polar_manifest


if __name__ == "__main__":
    trainer.DEFAULT_OUTPUT = trainer.ROOT / "finetune_pim_polar_multiscale_identity"
    trainer.main(
        model_class=FastFoundationStereoPolarPIM,
        architecture_name="FFS_four_scale_PIM_two_channel_DoLP_linear_AoLP_identity_init",
        fusion_description=(
            "joint two-channel polarization encoders; four-scale WaveletPIM "
            "two-output cat+Conv1x1; zero-initialized outer residual gates"
        ),
        dolp_normalization="DoLP=PNG/255; AoLP=2*PNG/255-1; no ImageNet normalization",
        dataset_class=RGBNIRPolarPseudoDataset,
        dataset_extra_args=("rgb_aolp_dir", "nir_aolp_dir"),
        manifest_writer=save_polar_manifest,
        auxiliary_input=(
            "two channels [DoLP in 0..1, shifted linear AoLP in -1..1]; "
            "uint8 grayscale rectification before normalization; "
            "AoLP PNG encodes (theta+pi/2)/pi; no double-angle encoding; "
            "input conv weights: sum RGB weights / 2 for each of two channels"
        ),
        auxiliary_label="DoLP_AoLP",
    )
