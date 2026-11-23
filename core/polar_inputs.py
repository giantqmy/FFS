"""Read the user's uint8 DoLP/AoLP PNG encoding for two-channel CNN inputs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_polar_png(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read polarization PNG: {path}")
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"Expected single-channel uint8 polarization PNG: {path}")
    return image


def rectify_polar_inputs(
    dolp: np.ndarray, aolp: np.ndarray, calibration: dict, side: str,
) -> np.ndarray:
    width, height = calibration["size"]
    for label, image in (("DoLP", dolp), ("AoLP", aolp)):
        if image is None or image.shape != (height, width) or image.dtype != np.uint8:
            raise ValueError(f"{side} {label} must be single-channel uint8 {width}x{height}")
    map_x, map_y = calibration[f"map_{side}"]
    dolp_rectified = cv2.remap(
        dolp, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    aolp_rectified = cv2.remap(
        aolp, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    dolp_normalized = dolp_rectified.astype(np.float32) / 255.0
    aolp_normalized = aolp_rectified.astype(np.float32) / 255.0 * 2.0 - 1.0
    return np.stack((dolp_normalized, aolp_normalized), axis=-1)
