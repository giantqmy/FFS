"""Shallow DoLP/intensity image fusion before the pretrained FFS encoders."""

from __future__ import annotations

import torch
from torch import nn

from core.pim_fusion import DOLPPIMFeatureFusion


class ShallowDoLPInputFusion(nn.Module):
    """Predict a bounded RGB residual from intensity and grayscale DoLP.

    Inputs follow the existing dataset's 0..255 floating-point convention.
    Only this small CNN sees DoLP; FFS features are extracted after fusion.
    """

    def __init__(self):
        super().__init__()
        channels = 16
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
        )
        self.dolp_encoder = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, 3, 3, padding=1),
        )
        # Start exactly at the intensity baseline, without a second zero gate.
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def fuse_features(self, image_feature: torch.Tensor, dolp_feature: torch.Tensor) -> torch.Tensor:
        return torch.cat((image_feature, dolp_feature), dim=1)

    def forward(self, image: torch.Tensor, dolp: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Intensity input must be Bx3xHxW")
        if dolp.ndim != 4 or dolp.shape[1] not in (1, 3):
            raise ValueError("DoLP input must be Bx1xHxW or replicated Bx3xHxW")
        if image.shape[0] != dolp.shape[0] or image.shape[-2:] != dolp.shape[-2:]:
            raise ValueError("Intensity and DoLP must have matching batch and image sizes")
        image = image.float()
        intensity_feature = self.image_encoder(image / 255.0)
        dolp_feature = self.dolp_encoder(dolp[:, :1].float() / 255.0)
        residual = self.decoder(self.fuse_features(intensity_feature, dolp_feature))
        # Keep the original three-channel interface and avoid sigmoid image
        # reconstruction, which would change every input at initialization.
        return (image + 25.5 * torch.tanh(residual.float())).clamp(0.0, 255.0)


class ShallowDoLPInputPIM(ShallowDoLPInputFusion):
    """Fuse shallow 16-channel features with PIM, then decode an image residual."""

    def __init__(self):
        super().__init__()
        self.pim_fusion = DOLPPIMFeatureFusion(16)
        self.decoder = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 3, 3, padding=1),
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def fuse_features(self, image_feature: torch.Tensor, dolp_feature: torch.Tensor) -> torch.Tensor:
        return self.pim_fusion(image_feature, dolp_feature)


class FastFoundationStereoInputFusion(nn.Module):
    """Fuse each intensity/DoLP pair before the otherwise unchanged FFS model."""

    def __init__(self, base_model: nn.Module, *, fusion_class=ShallowDoLPInputFusion):
        super().__init__()
        self.base_model = base_model
        self.fusion_left = fusion_class()
        self.fusion_right = fusion_class()
        self.register_buffer("input_fusion_dolp", torch.tensor(True))

    @property
    def args(self):
        return self.base_model.args

    def forward(self, image_left, image_right, dolp_left, dolp_right, **kwargs):
        left = self.fusion_left(image_left, dolp_left)
        right = self.fusion_right(image_right, dolp_right)
        return self.base_model(left, right, **kwargs)


class FastFoundationStereoInputPIM(FastFoundationStereoInputFusion):
    """Put one independent shallow PIM/decoder before each FFS image input."""

    def __init__(self, base_model: nn.Module, *, zero_dolp: bool = False):
        super().__init__(base_model, fusion_class=ShallowDoLPInputPIM)
        self.register_buffer("input_fusion_pim", torch.tensor(True))
        if zero_dolp:
            self.register_buffer("input_pim_zero_dolp", torch.tensor(True))

    def forward(self, image_left, image_right, dolp_left, dolp_right, **kwargs):
        if hasattr(self, "input_pim_zero_dolp"):
            dolp_left = torch.zeros_like(dolp_left)
            dolp_right = torch.zeros_like(dolp_right)
        return super().forward(image_left, image_right, dolp_left, dolp_right, **kwargs)
