"""Public command-line entry point for core simulation stages.

The wrapper keeps launch cleanup and completion recording outside the numerical
backend. Programmatic callers can therefore use the same stage manager without
depending on dashboard lifecycle state.
"""

from __future__ import annotations

from typing import Any

from analysis.common.dashboard_cleanup import apply_dashboard_launch_cleanup_from_env
from analysis.common.run_transcript import get_active_recorder
from analysis.common.ui_progress import record_progress_completion_summary
from analysis.stages.manager import run_core_analysis


def _status_for_exit_code(exit_code: int) -> str:
    if exit_code == 0:
        return "completed"
    if exit_code == 130:
        return "cancelled"
    return "failed"


def main(argv=None) -> int:
    """Run the selected core stages and persist a terminal completion summary."""
    apply_dashboard_launch_cleanup_from_env()
    status = "failed"
    exit_code = 1
    try:
        exit_code = int(run_core_analysis(argv=argv) or 0)
        status = _status_for_exit_code(exit_code)
        return exit_code
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        exit_code = int(code)
        status = _status_for_exit_code(exit_code)
        raise
    finally:
        summary: dict[str, Any] = {
            "status": status,
            "completed": [{"name": "core_stages", "exit_code": exit_code}] if status == "completed" else [],
            "failed": [{"name": "core_stages", "exit_code": exit_code}] if status in {"failed", "cancelled"} else [],
            "message": f"Core stage runner exited with code {exit_code}.",
        }
        recorder = get_active_recorder()
        if recorder is not None:
            recorder.record_completion_summary(**summary)
        record_progress_completion_summary(summary)


if __name__ == "__main__":
    raise SystemExit(main())
