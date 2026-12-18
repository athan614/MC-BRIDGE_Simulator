"""Run a small deterministic MC-BRIDGE sequence from the base configuration."""

from __future__ import annotations

import sys
from pathlib import Path

# Run by path from a checkout, import that checkout rather than another copy
# that the interpreter can reach. A copy of this file outside a checkout
# changes nothing and uses the installed package.
for _parent in Path(__file__).resolve().parents:
    if all((_parent / _name / "__init__.py").is_file() for _name in ("analysis", "src", "mc_bridge")):
        if sys.path[:1] != [str(_parent)]:
            sys.path.insert(0, str(_parent))
        break

from analysis.common.config_runtime import load_processed_config
from mc_bridge import __version__, run_sequence
from src.config_utils import preprocess_config


def main() -> None:
    """Execute a short noise-free run suitable for an installation check."""

    base_config = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    config = load_processed_config(preprocess_config, base_config)
    config["sim"]["deterministic_mode"] = True
    config["show_progress"] = False
    config["disable_progress"] = True
    config["detection"]["sequence_length"] = 8
    config["detection"]["show_progress"] = False
    config["pipeline"].update(
        {
            "modulation": "MoSK",
            "sequence_length": 8,
            "Nm_per_symbol": 5_000,
            "random_seed": 7,
            "enable_isi": False,
            "mosk_comparator": ">",
            "show_progress": False,
            "verbose": False,
        }
    )

    result = run_sequence(config)
    print(f"MC-BRIDGE {__version__}")
    print(f"mode={result['modulation']} symbols=8 SER={result['SER']:.6g}")


if __name__ == "__main__":
    main()
