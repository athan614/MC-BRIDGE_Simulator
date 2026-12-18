"""Run a short direct engine sequence with the three optional engine settings.

The run uses a reflecting gate plane (``transport.boundary``), a fixed readout
window at an explicit start time (``detection.decision_window_anchor: offset``)
and leading warm-up symbols that are simulated but not scored
(``pipeline.warmup_symbols``). The offset window and the warm-up are options for
direct engine calls at a fixed symbol period; the packaged analysis stages
refuse them at launch.
"""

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
    """Execute a short noise-free run with the three engine options set."""

    base_config = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    config = load_processed_config(preprocess_config, base_config)
    config["sim"]["deterministic_mode"] = True
    config["show_progress"] = False
    config["disable_progress"] = True
    config["transport"]["boundary"] = "reflecting_plane"
    config["detection"].update(
        {
            "sequence_length": 10,
            "show_progress": False,
            # The offset anchor needs the fixed policy: [12 s, 48 s] of each 60 s symbol.
            "decision_window_policy": "fixed",
            "decision_window_anchor": "offset",
            "decision_window_start_s": 12.0,
            "decision_window_s": 36.0,
        }
    )
    config["pipeline"].update(
        {
            "modulation": "MoSK",
            "symbol_period_s": 60.0,
            "sequence_length": 10,
            "warmup_symbols": 2,
            "Nm_per_symbol": 5_000,
            "random_seed": 7,
            "enable_isi": False,
            "mosk_comparator": ">",
            "show_progress": False,
            "verbose": False,
        }
    )

    result = run_sequence(config)
    start_s = result["detection_window_start_s"]
    window_s = result["detection_window_s"]
    print(f"MC-BRIDGE {__version__}")
    print(f"mode={result['modulation']} boundary={result['transport_boundary']}")
    print(
        f"symbols={result['sequence_length']} warmup={result['warmup_symbols']} "
        f"scored={result['scored_symbols']} SER={result['SER']:.6g}"
    )
    print(
        f"window anchor={result['detection_window_anchor']} "
        f"start={start_s:g} s end={start_s + window_s:g} s length={window_s:g} s"
    )


if __name__ == "__main__":
    main()
