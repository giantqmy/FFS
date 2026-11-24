"""Compatibility entry point. Prefer finetune_rgb_nir_pseudo_disp.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    from finetune_rgb_nir_pseudo_disp import main
    sys.argv = [
        sys.argv[0], "--separate-encoders",
        "--output", str(ROOT / "finetune_rgb_nir_separate_encoders_epoch5"),
        "--epochs", "5", *sys.argv[1:],
    ]
    main()
