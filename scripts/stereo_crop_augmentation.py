"""Synchronized random crops for rectified stereo training batches."""

from __future__ import annotations

import random

import torch


class RandomStereoCrop:
    def __init__(
        self, size: tuple[int, int], probability: float = 1.0, max_attempts: int = 10,
    ):
        if len(size) != 2 or any(dimension < 64 or dimension % 32 for dimension in size):
            raise ValueError("Crop height and width must be multiples of 32 and >= 64")
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Crop probability must be in [0,1]")
        if max_attempts < 1:
            raise ValueError("Crop max attempts must be >= 1")
        self.size = tuple(size)
        self.probability = probability
        self.max_attempts = max_attempts

    def validate_size(self, height: int, width: int) -> None:
        if self.size[0] > height or self.size[1] > width:
            raise ValueError(f"Crop {self.size} exceeds rectified image {(height, width)}")

    def __call__(self, batch: dict, rng: random.Random) -> dict:
        batch_size, _, height, width = batch["left"].shape
        self.validate_size(height, width)
        if self.probability == 0.0 or (
            self.probability < 1.0 and rng.random() >= self.probability
        ):
            return batch
        crop_height, crop_width = self.size
        spatial_names = [
            name for name, value in batch.items()
            if isinstance(value, torch.Tensor) and value.ndim == 4
            and value.shape[0] == batch_size and value.shape[-2:] == (height, width)
        ]
        required = {"left", "right", "left_dolp", "right_dolp", "disp", "valid"}
        if not required.issubset(spatial_names):
            raise ValueError("Stereo images, auxiliary features, disparity and mask must be aligned")
        crops = {name: [] for name in spatial_names}
        origins = []
        local_x = torch.arange(crop_width, device=batch["disp"].device).view(1, 1, -1)
        for sample_index in range(batch_size):
            for unused_attempt in range(self.max_attempts):
                top = rng.randint(0, height - crop_height)
                left = rng.randint(0, width - crop_width)
                row_slice = slice(top, top + crop_height)
                column_slice = slice(left, left + crop_width)
                disparity = batch["disp"][sample_index, :, row_slice, column_slice]
                valid = batch["valid"][sample_index, :, row_slice, column_slice].bool()
                valid = (
                    valid & torch.isfinite(disparity) & (disparity > 0.0)
                    & ((local_x - disparity) >= 0.0)
                )
                if valid.any():
                    break
            else:
                raise ValueError(
                    f"No valid stereo supervision in {self.max_attempts} crop attempts for "
                    f"{batch['key'][sample_index]}; increase crop width or crop-max-attempts"
                )
            for name in spatial_names:
                crops[name].append(batch[name][sample_index, :, row_slice, column_slice])
            crops["valid"][-1] = valid
            crops["disp"][-1] = torch.where(valid, disparity, torch.zeros_like(disparity))
            origins.append((left, top))
        result = dict(batch)
        result.update({name: torch.stack(values) for name, values in crops.items()})
        result["crop_origin_xy"] = torch.tensor(origins, dtype=torch.int64)
        return result
