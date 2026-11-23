"""Four-scale identity-initialized PIM with joint two-channel DoLP/AoLP encoding."""

from __future__ import annotations

import copy

import torch
from torch import nn

from core.pim_ffs_multiscale import (
    FastFoundationStereoPIMMultiScale,
    MultiScalePIMFeatureAdapter,
)


def convert_polar_stem(encoder: nn.Module) -> None:
    for name, module in encoder.named_modules():
        if isinstance(module, nn.Conv2d):
            if not name or module.in_channels != 3 or module.groups != 1:
                raise ValueError("Expected the FFS encoder's first convolution to have 3 inputs")
            replacement = copy.deepcopy(module)
            replacement.in_channels = 2
            replacement.weight = nn.Parameter(
                module.weight.detach().sum(dim=1, keepdim=True).repeat(1, 2, 1, 1) / 2.0
            )
            parent_name, _, child_name = name.rpartition(".")
            parent = encoder.get_submodule(parent_name) if parent_name else encoder
            parent._modules[child_name] = replacement
            return
    raise ValueError("No input convolution found in FFS feature encoder")


class PolarPIMFeatureAdapter(MultiScalePIMFeatureAdapter):
    """Accept pre-normalized [DoLP, linear AoLP] tensors with no RGB normalization."""

    def __init__(self, primary_feature: nn.Module):
        super().__init__(primary_feature, identity_init=True)
        convert_polar_stem(self.dolp_feature_left)
        convert_polar_stem(self.dolp_feature_right)
        self.register_buffer("polar_two_channel", torch.tensor(True))

    def set_auxiliary(self, left: torch.Tensor, right: torch.Tensor) -> None:
        if left.ndim != 4 or right.ndim != 4 or left.shape[1] != 2 or right.shape[1] != 2:
            raise ValueError("Polarization inputs must be Bx2xHxW in [DoLP, AoLP] order")
        if left.shape != right.shape:
            raise ValueError(f"Left/right polarization shapes differ: {left.shape}/{right.shape}")
        self._dolp_left = left
        self._dolp_right = right

    def normalize_dolp(self, image: torch.Tensor) -> torch.Tensor:
        return image


class FastFoundationStereoPolarPIM(FastFoundationStereoPIMMultiScale):
    """Use four cat+Conv PIMs per view and zero-initialized outer residual gates."""

    def __init__(self, base_model: nn.Module):
        nn.Module.__init__(self)
        self.base_model = base_model
        self.base_model.feature = PolarPIMFeatureAdapter(self.base_model.feature)
