"""Compatibility entry point. Prefer finetune_rgb_nir_depth.py."""

from __future__ import annotations

import sys
from finetune_rgb_nir_sparse_depth import DEFAULTS, ROOT

if __name__ == "__main__":
    from finetune_rgb_nir_depth import main
    sys.argv = [
        sys.argv[0], *DEFAULTS,
        "--output", str(ROOT / "finetune_rgb_nir_sparse_depth_lidar_metrics"),
        "--depth-suffix", "_depth_gt_sparse_u16.png",
        "--sparse-lidar-validation", *sys.argv[1:],
    ]
    main()
