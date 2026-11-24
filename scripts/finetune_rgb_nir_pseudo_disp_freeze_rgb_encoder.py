"""Fine-tune FFS with a frozen RGB encoder and a trainable NIR encoder."""

from __future__ import annotations

import finetune_rgb_nir_pseudo_disp_separate_encoders as trainer


if __name__ == "__main__":
    trainer.trainer.DEFAULT_OUTPUT = (
        trainer.trainer.ROOT / "finetune_rgb_nir_freeze_rgb_encoder_epoch5"
    )
    trainer.trainer.DEFAULT_EPOCHS = 5
    trainer.trainer.main(
        model_transform=trainer.separate_rgb_nir_features,
        architecture_name=(
            "FFS_independent_RGB_NIR_encoders_frozen_RGB_trainable_NIR_stereo"
        ),
        freeze_module_paths=("feature.rgb_feature",),
    )
