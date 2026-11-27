"""统一训练入口：从 YAML 载入训练配置，并允许命令行覆盖配置项。"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "train.yaml"
TRAINERS = {
    "depth": "finetune_rgb_nir_depth",
    "pseudo": "finetune_rgb_nir_pseudo_disp",
    "dolp-pim": "finetune_rgb_nir_dolp_pim_pseudo_disp",
    "dolp-architecture": "finetune_rgb_nir_pseudo_disp_pim_dolp",
}


def _config_tokens(options: dict[str, Any]) -> list[str]:
    """Translate YAML option names and values to the existing trainer CLI format."""
    tokens: list[str] = []
    for key, value in options.items():
        if key in {"trainer", "train_pim_only"} or value is None or value is False:
            continue
        option = "--" + key.replace("_", "-")
        if value is True:
            tokens.append(option)
        elif isinstance(value, (list, tuple)):
            tokens.extend((option, *(str(item) for item in value)))
        else:
            tokens.extend((option, str(value)))
    return tokens


def _apply_boolean_overrides(config_tokens: list[str], cli_tokens: list[str]) -> list[str]:
    """Support --no-flag for boolean flags enabled by the YAML profile."""
    result = list(config_tokens)
    for token in cli_tokens:
        if token.startswith("--no-"):
            enabled = "--" + token[5:]
            result = [value for value in result if value != enabled]
        else:
            result.append(token)
    return result


def load_profile(path: Path, name: str) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    profiles = data.get("profiles")
    if not isinstance(profiles, dict) or name not in profiles:
        available = ", ".join(profiles or {})
        raise ValueError(f"Unknown profile {name!r} in {path}. Available: {available}")
    profile = profiles[name]
    if not isinstance(profile, dict) or profile.get("trainer") not in TRAINERS:
        raise ValueError(f"Profile {name!r} must define a valid trainer: {', '.join(TRAINERS)}")
    return profile


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="示例：python scripts/train.py --profile dolp-input-pim --check-data-only",
        add_help=False,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile")
    parser.add_argument("-h", "--help", action="store_true")
    known, remaining = parser.parse_known_args(argv)
    if known.help:
        parser.print_help()
        print("\n可用训练器：" + ", ".join(TRAINERS))
        config = yaml.safe_load(known.config.read_text(encoding="utf-8-sig"))
        print("可用配置：" + ", ".join(config.get("profiles", {})))
        return
    if not known.profile:
        parser.error("--profile is required")

    profile = load_profile(known.config, known.profile)
    trainer_name = profile["trainer"]
    options = _apply_boolean_overrides(_config_tokens(profile), remaining)
    module = importlib.import_module(TRAINERS[trainer_name])
    if trainer_name == "dolp-pim":
        module.main(argv=options, train_pim_only=bool(profile.get("train_pim_only", False)))
    else:
        module.main(argv=options)


if __name__ == "__main__":
    main()
