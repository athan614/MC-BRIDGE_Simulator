"""Public command-line entry point for the registered analysis pipeline.

Stage selection and execution are delegated to the manager so CLI and dashboard
launches share ordering, resume, and failure semantics.
"""

from __future__ import annotations

from analysis.common.dashboard_cleanup import apply_dashboard_launch_cleanup_from_env
from analysis.stages.manager import run_full_pipeline


def main(argv=None) -> int:
    """Apply launch cleanup and execute the requested pipeline stages."""
    apply_dashboard_launch_cleanup_from_env()
    return run_full_pipeline(argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
