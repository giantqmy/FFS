"""Full-frame RGB/NIR fine-tuning with independent intensity feature encoders."""

from __future__ import annotations

import finetune_rgb_nir_pseudo_disp as trainer
from core.rgb_nir_separate_features import separate_rgb_nir_features


if __name__ == "__main__":
    trainer.DEFAULT_OUTPUT = trainer.ROOT / "finetune_rgb_nir_separate_encoders_epoch5"
    trainer.DEFAULT_EPOCHS = 5
    trainer.main(
        model_transform=separate_rgb_nir_features,
        architecture_name="FFS_independent_RGB_and_NIR_intensity_encoders_no_augmentation",
    )
