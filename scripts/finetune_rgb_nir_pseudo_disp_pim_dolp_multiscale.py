"""Compatibility entry point. Prefer finetune_rgb_nir_pseudo_disp_pim_dolp.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    from finetune_rgb_nir_pseudo_disp_pim_dolp import main
    sys.argv = [
        sys.argv[0], "--architecture", "multiscale",
        "--output", str(ROOT / "finetune_rgb_nir_pim_dolp_multiscale"),
        *sys.argv[1:],
    ]
    main()
