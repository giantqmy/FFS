"""FFS with separate intensity and polarization stereo cost volumes.

Following DPS-Net's two correlation branches, matching evidence stays separate
until the recurrent motion encoder. Context comes from the intensity features.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from core.foundation_stereo import normalize_image
from core.geometry import Combined_Geo_Encoding_Volume
from core.polar_pim_ffs import convert_polar_stem
from core.submodule import (
    build_concat_volume_optimized_pytorch1,
    build_gwc_volume_optimized_pytorch1,
    build_gwc_volume_triton,
    disparity_regression,
)
from Utils import AMP_DTYPE


def build_cost_volume(branch, left, right, max_disp, groups, normalize, implementation):
    """Build and aggregate one modality's FFS GWC and concatenation volume."""
    if implementation == "pytorch1":
        build_gwc = build_gwc_volume_optimized_pytorch1
    elif implementation == "triton":
        build_gwc = build_gwc_volume_triton
    else:
        raise ValueError(f"Invalid cost-volume implementation: {implementation}")
    correlation = build_gwc(left[0], right[0], max_disp // 4, groups, normalize=normalize)
    concatenation = build_concat_volume_optimized_pytorch1(
        branch.proj_cmb(left[0]), branch.proj_cmb(right[0]), maxdisp=max_disp // 4,
    )
    volume = branch.corr_stem(torch.cat((correlation, concatenation), dim=1))
    volume = branch.corr_feature_att(volume, left[0])
    return branch.cost_agg(volume, left)


class PolarCostBranch(nn.Module):
    """One shared two-channel encoder and an independent cost aggregator."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.feature = copy.deepcopy(base_model.feature)
        convert_polar_stem(self.feature)
        self.proj_cmb = copy.deepcopy(base_model.proj_cmb)
        self.corr_stem = copy.deepcopy(base_model.corr_stem)
        self.corr_feature_att = copy.deepcopy(base_model.corr_feature_att)
        self.cost_agg = copy.deepcopy(base_model.cost_agg)


class FastFoundationStereoDualCost(nn.Module):
    """Shared RGB/NIR encoder, shared DoLP/AoLP encoder, two cost volumes."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        if hasattr(base_model.feature, "primary_feature") or hasattr(base_model.feature, "rgb_feature"):
            raise ValueError("Dual-cost initialization requires the original shared FFS encoder")
        self.base_model = base_model
        self.polar_branch = PolarCostBranch(base_model)
        self.register_buffer("dual_cost_volume", torch.tensor(True))
        self.register_buffer("polar_two_channel", torch.tensor(True))

        # Preserve the pretrained intensity response and learn the extra input
        # columns for polarization matching evidence during fine-tuning.
        motion = base_model.update_block.encoder
        original = motion.convc1
        expected_channels = (
            base_model.args.corr_levels * (2 * base_model.args.corr_radius + 1)
            * (base_model.volume_dim + 1)
        )
        if original.in_channels != expected_channels or original.groups != 1:
            raise ValueError("Expected the original FFS motion encoder correlation channels")
        expanded = nn.Conv2d(
            original.in_channels * 2, original.out_channels,
            kernel_size=original.kernel_size, stride=original.stride,
            padding=original.padding, dilation=original.dilation,
            bias=original.bias is not None, padding_mode=original.padding_mode,
        ).to(device=original.weight.device, dtype=original.weight.dtype)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :original.in_channels].copy_(original.weight)
            if original.bias is not None:
                expanded.bias.copy_(original.bias)
        motion.convc1 = expanded

    @property
    def args(self):
        return self.base_model.args

    def forward(
        self, image_left, image_right, polar_left, polar_right, *,
        iters=12, test_mode=False, low_memory=False, init_disp=None,
        profile=False, optimize_build_volume="pytorch1",
    ):
        if image_left.ndim != 4 or image_left.shape[1] != 3 or image_right.shape != image_left.shape:
            raise ValueError("RGB/NIR inputs must be matching Bx3xHxW tensors")
        batch, _, height, width = image_left.shape
        expected_polar = (batch, 2, height, width)
        if polar_left.shape != expected_polar or polar_right.shape != expected_polar:
            raise ValueError("Polarization inputs must be matching Bx2xHxW [DoLP, AoLP] tensors")
        if iters < 1:
            raise ValueError("At least one disparity update is required")
        base = self.base_model
        low_memory = low_memory or self.args.get("low_memory", False)
        image_left, image_right = normalize_image(image_left), normalize_image(image_right)
        with torch.amp.autocast("cuda", enabled=self.args.mixed_precision, dtype=AMP_DTYPE):
            intensity_features = base.feature(torch.cat((image_left, image_right), dim=0))
            polar_features = self.polar_branch.feature(torch.cat((polar_left, polar_right), dim=0))
            intensity_left = [feature[:batch] for feature in intensity_features]
            intensity_right = [feature[batch:] for feature in intensity_features]
            polarization_left = [feature[:batch] for feature in polar_features]
            polarization_right = [feature[batch:] for feature in polar_features]
            intensity_volume = build_cost_volume(
                base, intensity_left, intensity_right, self.args.max_disp,
                base.cv_group, self.args.normalize, optimize_build_volume,
            )
            polar_volume = build_cost_volume(
                self.polar_branch, polarization_left, polarization_right, self.args.max_disp,
                base.cv_group, self.args.normalize, optimize_build_volume,
            )
            if init_disp is None:
                probabilities = base.classifier(intensity_volume).squeeze(1).softmax(dim=1)
                init_disp = disparity_regression(probabilities, self.args.max_disp // 4)
            # FFS context, attention and upsampling use intensity inputs only.
            context = list(base.cnet(*intensity_left[:3]))
            hidden = [torch.tanh(pair[0]) for pair in context]
            inputs = [torch.relu(pair[1]) for pair in context]
            inputs = [base.cam(value) * value for value in inputs]
            attention = [base.sam(value) for value in inputs]
            stem_2x = base.stem_2(image_left)

        intensity_geometry = Combined_Geo_Encoding_Volume(
            intensity_left[0].to(base.dtype), intensity_right[0].to(base.dtype),
            intensity_volume.to(base.dtype), num_levels=self.args.corr_levels,
        )
        polar_geometry = Combined_Geo_Encoding_Volume(
            polarization_left[0].to(base.dtype), polarization_right[0].to(base.dtype),
            polar_volume.to(base.dtype), num_levels=self.args.corr_levels,
        )
        _, _, feature_height, feature_width = init_disp.shape
        coords = torch.arange(feature_width, device=init_disp.device, dtype=torch.float32)
        coords = coords.reshape(1, 1, feature_width, 1).repeat(batch, feature_height, 1, 1)
        disparity = init_disp.to(base.dtype)
        predictions = []
        for iteration in range(iters):
            disparity = disparity.detach()
            intensity_evidence = intensity_geometry(disparity, coords, dx=base.dx, low_memory=low_memory)
            polar_evidence = polar_geometry(disparity, coords, dx=base.dx, low_memory=low_memory)
            evidence = torch.cat((intensity_evidence, polar_evidence), dim=1).to(base.dtype)
            with torch.amp.autocast("cuda", enabled=self.args.mixed_precision, dtype=AMP_DTYPE):
                hidden, mask_features, delta = base.update_block(hidden, inputs, evidence, disparity, attention)
            disparity = disparity + delta.to(base.dtype)
            if test_mode and iteration < iters - 1:
                continue
            prediction = base.upsample_disp(disparity, mask_features.to(base.dtype), stem_2x.to(base.dtype))
            predictions.append(prediction)
        if test_mode:
            return predictions[-1]
        return init_disp, predictions
