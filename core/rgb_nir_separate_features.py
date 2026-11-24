"""Independent RGB/NIR feature encoders with the native FFS feature interface."""

from __future__ import annotations

import copy

import torch
from torch import nn


class SeparateRGBNIRFeatures(nn.Module):
    """Route the left/right batch halves through independently trained encoders."""

    def __init__(self, feature: nn.Module):
        super().__init__()
        self.rgb_feature = feature
        self.nir_feature = copy.deepcopy(feature)
        self.d_out = list(feature.d_out)

    def forward(self, image_pair: torch.Tensor) -> list[torch.Tensor]:
        if image_pair.ndim != 4 or image_pair.shape[0] < 2 or image_pair.shape[0] % 2:
            raise ValueError("Expected concatenated RGB/NIR inputs with even batch size")
        batch = image_pair.shape[0] // 2
        rgb = self.rgb_feature(image_pair[:batch])
        nir = self.nir_feature(image_pair[batch:])
        if len(rgb) != len(nir) or len(rgb) != len(self.d_out):
            raise ValueError("RGB/NIR encoders must return the same FFS feature scales")
        features = []
        for rgb_feature, nir_feature in zip(rgb, nir):
            if rgb_feature.shape != nir_feature.shape:
                raise ValueError("RGB/NIR feature shapes must match at every scale")
            features.append(torch.cat((rgb_feature, nir_feature), dim=0))
        return features


def separate_rgb_nir_features(model: nn.Module) -> nn.Module:
    if isinstance(model.feature, SeparateRGBNIRFeatures):
        raise ValueError("Model already has independent RGB/NIR feature encoders")
    model.feature = SeparateRGBNIRFeatures(model.feature)
    return model
