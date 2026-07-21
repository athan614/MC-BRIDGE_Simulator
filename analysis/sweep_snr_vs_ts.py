#!/usr/bin/env python3
"""Compatibility entry point for the modular Stage 9 symbol-period sweep."""

from __future__ import annotations

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from analysis.stages.stage09_ts_sweep import main


if __name__ == "__main__":
    raise SystemExit(main())
