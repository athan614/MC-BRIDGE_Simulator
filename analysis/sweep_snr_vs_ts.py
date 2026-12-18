#!/usr/bin/env python3
"""Compatibility entry point for the modular Stage 9 symbol-period sweep."""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

from analysis.stages.stage09_ts_sweep import main


if __name__ == "__main__":
    raise SystemExit(main())
