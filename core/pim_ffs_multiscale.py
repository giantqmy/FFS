"""Four-scale DoLP-PIM adapter for a pretrained Fast-FoundationStereo model."""

from __future__ import annotations

import copy

import torch
from torch import nn

from core.foundation_stereo import normalize_image
from core.pim_fusion import DOLPPIMFeatureFusion


class MultiScalePIMFeatureAdapter(nn.Module):
    """Fuse left/right intensity and DoLP features at all four FFS scales."""

    def __init__(self, primary_feature: nn.Module, *, identity_init: bool = False):
        super().__init__()
        self.primary_feature = primary_feature
        self.dolp_feature_left = copy.deepcopy(primary_feature)
        self.dolp_feature_right = copy.deepcopy(primary_feature)
        self.d_out = list(primary_feature.d_out)
        self.fusion_left = nn.ModuleList(
            DOLPPIMFeatureFusion(int(channels)) for channels in self.d_out
        )
        self.fusion_right = nn.ModuleList(
            DOLPPIMFeatureFusion(int(channels)) for channels in self.d_out
        )
        if identity_init:
            self.residual_scale = nn.Parameter(torch.zeros(len(self.d_out)))
        self._dolp_left: torch.Tensor | None = None
        self._dolp_right: torch.Tensor | None = None

    def set_auxiliary(self, left: torch.Tensor, right: torch.Tensor) -> None:
        if left.ndim != 4 or right.ndim != 4 or left.shape[1] != 3 or right.shape[1] != 3:
            raise ValueError(
                f"DoLP inputs must be Bx3xHxW; got left={tuple(left.shape)}, "
                f"right={tuple(right.shape)}"
            )
        if left.shape != right.shape:
            raise ValueError(f"Left/right DoLP input shapes differ: {left.shape}/{right.shape}")
        self._dolp_left = left
        self._dolp_right = right

    def clear_auxiliary(self) -> None:
        self._dolp_left = None
        self._dolp_right = None

    def normalize_dolp(self, image: torch.Tensor) -> torch.Tensor:
        return normalize_image(image)

    def forward(self, primary_pair: torch.Tensor) -> list[torch.Tensor]:
        if self._dolp_left is None or self._dolp_right is None:
            raise RuntimeError("PIM auxiliary DoLP inputs were not set before FFS forward")
        batch = self._dolp_left.shape[0]
        if primary_pair.shape[0] != 2 * batch:
            raise ValueError(
                f"Expected primary pair batch {2 * batch}, got {primary_pair.shape[0]}"
            )

        primary = self.primary_feature(primary_pair)
        left_dolp = self.dolp_feature_left(self.normalize_dolp(self._dolp_left))
        right_dolp = self.dolp_feature_right(self.normalize_dolp(self._dolp_right))
        expected_scales = len(self.d_out)
        if not (
            len(primary) == len(left_dolp) == len(right_dolp) == expected_scales
        ):
            raise ValueError(
                "FFS and DoLP encoders must return the same four feature scales; "
                f"got primary/left/right={len(primary)}/{len(left_dolp)}/{len(right_dolp)}"
            )

        fused = []
        for scale, (image_feature, left_feature, right_feature) in enumerate(
            zip(primary, left_dolp, right_dolp)
        ):
            image_left, image_right = image_feature[:batch], image_feature[batch:]
            if image_left.shape != left_feature.shape or image_right.shape != right_feature.shape:
                raise ValueError(
                    f"S0/DoLP feature mismatch at scale {scale}: "
                    f"left={tuple(image_left.shape)}/{tuple(left_feature.shape)}, "
                    f"right={tuple(image_right.shape)}/{tuple(right_feature.shape)}"
                )
            fused_pair = torch.cat((
                self.fusion_left[scale](image_left, left_feature),
                self.fusion_right[scale](image_right, right_feature),
            ), dim=0)
            if hasattr(self, "residual_scale"):
                fused_pair = image_feature + self.residual_scale[scale] * (
                    fused_pair - image_feature
                )
            fused.append(fused_pair)
        return fused


class FastFoundationStereoPIMMultiScale(nn.Module):
    """FFS model with independent DoLP encoders and PIMs at x4/x8/x16/x32."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        self.base_model.feature = MultiScalePIMFeatureAdapter(self.base_model.feature)

    @property
    def args(self):
        return self.base_model.args

    def forward(
        self,
        image_left: torch.Tensor,
        image_right: torch.Tensor,
        dolp_left: torch.Tensor,
        dolp_right: torch.Tensor,
        **kwargs,
    ):
        adapter = self.base_model.feature
        adapter.set_auxiliary(dolp_left, dolp_right)
        try:
            return self.base_model(image_left, image_right, **kwargs)
        finally:
            adapter.clear_auxiliary()


class FastFoundationStereoPIMMultiScaleIdentity(FastFoundationStereoPIMMultiScale):
    """Multi-scale PIM whose initial output exactly matches the intensity features."""

    def __init__(self, base_model: nn.Module):
        nn.Module.__init__(self)
        self.base_model = base_model
        self.base_model.feature = MultiScalePIMFeatureAdapter(
            self.base_model.feature, identity_init=True
        )


class UnitRangePIMFeatureAdapter(MultiScalePIMFeatureAdapter):
    """Normalize replicated grayscale DoLP only by dividing by 255."""

    def __init__(self, primary_feature: nn.Module):
        super().__init__(primary_feature, identity_init=True)
        self.register_buffer("dolp_unit_range", torch.tensor(True))

    def normalize_dolp(self, image: torch.Tensor) -> torch.Tensor:
        return image / 255.0


class FastFoundationStereoPIMMultiScaleIdentityUnitRange(
    FastFoundationStereoPIMMultiScaleIdentity
):
    """Keep four-scale identity PIM unchanged except for DoLP input normalization."""

    def __init__(self, base_model: nn.Module):
        nn.Module.__init__(self)
        self.base_model = base_model
        self.base_model.feature = UnitRangePIMFeatureAdapter(self.base_model.feature)
