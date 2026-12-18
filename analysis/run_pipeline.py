"""Public command-line entry point for the registered analysis pipeline.

Stage selection and execution are delegated to the manager so CLI and dashboard
launches share ordering, resume, and failure semantics.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

from analysis.common.dashboard_cleanup import apply_dashboard_launch_cleanup_from_env
from analysis.stages.manager import run_full_pipeline


def main(argv=None) -> int:
    """Apply launch cleanup and execute the requested pipeline stages."""
    apply_dashboard_launch_cleanup_from_env()
    return run_full_pipeline(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
