"""Fine-tune FFS with wavelet-PIM fusion at feature scales x4, x8, x16 and x32."""

from __future__ import annotations

import finetune_rgb_nir_pseudo_disp_pim_dolp as trainer
from core.pim_ffs_multiscale import FastFoundationStereoPIMMultiScale


if __name__ == "__main__":
    trainer.DEFAULT_OUTPUT = trainer.ROOT / "finetune_rgb_nir_pim_dolp_multiscale"
    trainer.main(
        model_class=FastFoundationStereoPIMMultiScale,
        architecture_name=(
            "FFS_shared_S0_encoder_plus_independent_DoLP_encoders_"
            "wavelet_PIM_x4_x8_x16_x32"
        ),
        fusion_description=(
            "independent left RGB+RGB-DoLP and right NIR+NIR-DoLP "
            "wavelet-PIM fusion at all four native FFS scales: x4/x8/x16/x32"
        ),
    )
