"""Compatibility entry point. Prefer finetune_rgb_nir_depth.py."""

from __future__ import annotations

import sys
from finetune_rgb_nir_ibp_depth import DEFAULTS, ROOT

if __name__ == "__main__":
    from finetune_rgb_nir_depth import main
    sys.argv = [
        sys.argv[0], *DEFAULTS,
        "--output", str(ROOT / "finetune_rgb_nir_ibp_grouped"),
        "--feature-lr", "1e-6", "--lr", "1e-5", *sys.argv[1:],
    ]
    main()
