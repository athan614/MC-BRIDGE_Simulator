"""Public Python facade for MC-BRIDGE.

The facade provides a stable application-facing import while the numerical
components remain separated by channel, receiver, and detector under
:mod:`src`.
"""

from __future__ import annotations

from typing import Any

from ._version import __version__


def run_sequence(config: dict[str, Any]) -> dict[str, Any]:
    """Run one configured MC-BRIDGE symbol sequence.

    The numerical engine is imported lazily so version checks and packaging
    tools do not initialize the scientific stack.
    """

    from src.pipeline import run_sequence as _run_sequence

    return _run_sequence(config)


__all__ = ["__version__", "run_sequence"]
