"""Compatibility entry point. Prefer finetune_rgb_nir_depth.py."""

from __future__ import annotations

import sys
from finetune_rgb_nir_depth import main

if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--depth-suffix", "_depth_dense_u16.png",
        "--sparse-lidar-validation", "--require-independent-sparse-gt",
        *sys.argv[1:],
    ]
    main()
