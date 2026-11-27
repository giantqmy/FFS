"""Disparity supervision from pseudo labels and independent sparse LiDAR points."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from finetune_rgb_nir_depth import sequence_loss


def lidar_disparity_target(depth, focal_baseline, max_disp, min_depth, max_depth):
    """Convert rectified Z depth to disparity on the current (possibly cropped) grid."""
    if focal_baseline <= 0 or max_disp <= 0 or not 0 < min_depth < max_depth:
        raise ValueError("Invalid LiDAR geometry or depth range")
    valid = torch.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)
    safe_depth = torch.where(valid, depth.float(), torch.ones_like(depth, dtype=torch.float32))
    disparity = float(focal_baseline) / safe_depth
    xx = torch.arange(depth.shape[-1], device=depth.device).view(1, 1, 1, -1)
    valid = valid & (disparity > 0) & (disparity < max_disp) & ((xx - disparity) >= 0)
    return torch.where(valid, disparity, torch.zeros_like(disparity)), valid


def pseudo_lidar_sequence_loss(
    init_disp, predictions, pseudo_disp, pseudo_valid, lidar_depth,
    *, focal_baseline, max_disp, min_depth, max_depth, gamma, lidar_weight,
):
    """LiDAR wins at supervised points; pseudo labels supervise remaining pixels.

    Both terms use disparity pixels. Means are normalized independently, so the
    sparse term is not diluted by the much larger pseudo-label pixel count.
    Interpolate the predicted initial disparity to LiDAR coordinates instead of
    downsampling the sparse targets, which would discard most LiDAR points.
    """
    if lidar_weight <= 0:
        raise ValueError("LiDAR loss weight must be positive")
    lidar_disp, lidar_valid = lidar_disparity_target(
        lidar_depth, focal_baseline, max_disp, min_depth, max_depth,
    )
    pseudo_mask = pseudo_valid.bool() & ~lidar_valid
    pseudo_loss, details = sequence_loss(init_disp, predictions, pseudo_disp, pseudo_mask, gamma)
    initial_full = F.interpolate(
        init_disp.float(), size=lidar_disp.shape[-2:], mode="bilinear", align_corners=False,
    ) * (lidar_disp.shape[-1] / float(init_disp.shape[-1]))
    zero = init_disp.float().sum() * 0.0
    initial_loss = F.smooth_l1_loss(initial_full[lidar_valid], lidar_disp[lidar_valid]) if lidar_valid.any() else zero
    iterative_loss = zero
    for index, prediction in enumerate(predictions):
        if lidar_valid.any():
            iterative_loss = iterative_loss + gamma ** (len(predictions) - index - 1) * F.l1_loss(
                prediction.float()[lidar_valid], lidar_disp[lidar_valid],
            )
        else:
            iterative_loss = iterative_loss + prediction.float().sum() * 0.0
    lidar_loss = initial_loss + iterative_loss
    loss = pseudo_loss + lidar_weight * lidar_loss
    details.update({
        "loss": float(loss.detach()), "loss_pseudo": float(pseudo_loss.detach()),
        "loss_lidar": float(lidar_loss.detach()),
        "loss_lidar_weighted": float((lidar_weight * lidar_loss).detach()),
        "lidar_valid_pixels": int(lidar_valid.sum()),
        "pseudo_pixels_replaced": int((pseudo_valid.bool() & lidar_valid).sum()),
    })
    return loss, details


def local_lidar_depth_loss(
    predictions, lidar_depth, *, focal_baseline, max_disp, min_depth, max_depth,
    gamma, radius=5, min_disp=0.1,
):
    """Mean |fx*B/d(u+dx,v+dy)-Z_lidar| over each point's square neighborhood.

    Radius 5 means 11x11. Each overlapping point-neighbor pair remains an
    independent target; out-of-image neighbors are excluded, never padded.
    Prediction validity is not used to drop bad predictions. A fixed positive
    disparity floor stabilizes depth conversion, computed in float32.
    """
    if radius < 0 or not 0 < min_disp < max_disp:
        raise ValueError("Require radius >= 0 and 0 < minimum disparity < max_disp")
    _, centers = lidar_disparity_target(
        lidar_depth, focal_baseline, max_disp, min_depth, max_depth,
    )
    b, _, h, w = lidar_depth.shape
    center_indices = centers[:, 0].nonzero(as_tuple=False)
    offsets = torch.arange(-radius, radius + 1, device=lidar_depth.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    yy = center_indices[:, 1:2] + dy.flatten()[None]
    xx = center_indices[:, 2:3] + dx.flatten()[None]
    inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
    indices = ((center_indices[:, 0:1] * h + yy) * w + xx)[inside]
    target = lidar_depth[:, 0][centers[:, 0]].float()[:, None].expand_as(xx)[inside]
    loss = predictions[-1].float().sum() * 0.0
    for index, prediction in enumerate(predictions):
        if prediction.shape != lidar_depth.shape:
            raise ValueError("Local LiDAR loss expects full-resolution Bx1xHxW disparities")
        if indices.numel():
            sampled = prediction.float().reshape(-1)[indices]
            if not torch.isfinite(sampled).all():
                raise FloatingPointError("Non-finite predicted disparity in a LiDAR neighborhood")
            predicted_depth = float(focal_baseline) / sampled.clamp_min(min_disp)
            loss = loss + gamma ** (len(predictions) - index - 1) * (predicted_depth - target).abs().mean()
        else:
            loss = loss + prediction.float().sum() * 0.0
    return loss, {"lidar_valid_pixels": int(centers.sum()),
                  "lidar_neighborhood_pairs": indices.numel()}


def pseudo_local_lidar_sequence_loss(
    init_disp, predictions, pseudo_disp, pseudo_valid, lidar_depth,
    *, focal_baseline, max_disp, min_depth, max_depth, gamma, lidar_weight,
    radius=5, min_disp=0.1,
):
    """Keep both original pseudo loss terms/mask intact and add local depth L1."""
    pseudo_loss, details = sequence_loss(init_disp, predictions, pseudo_disp, pseudo_valid, gamma)
    lidar_loss, counts = local_lidar_depth_loss(
        predictions, lidar_depth, focal_baseline=focal_baseline, max_disp=max_disp,
        min_depth=min_depth, max_depth=max_depth, gamma=gamma, radius=radius,
        min_disp=min_disp,
    )
    loss = pseudo_loss + lidar_weight * lidar_loss
    details.update({
        "loss": float(loss.detach()), "loss_pseudo": float(pseudo_loss.detach()),
        "loss_lidar": float(lidar_loss.detach()),
        "loss_lidar_weighted": float((lidar_weight * lidar_loss).detach()),
        "pseudo_pixels_replaced": 0, **counts,
    })
    return loss, details
