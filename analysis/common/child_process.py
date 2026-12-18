"""Environment for the Python child processes that the tool starts.

The runners start their stages, studies and figure scripts as separate Python
processes, by path (``python -u analysis/run_final_analysis.py ...``). For a
script started by path, Python puts the script's own folder first on the
import path, not the current folder. Without help, such a child could import
``analysis``, ``src`` and ``mc_bridge`` from another copy that the interpreter
can reach first (an editable install of another checkout, a ``.pth`` file or a
``PYTHONPATH`` entry), run that code and write into that copy's results folder.

Every launch site therefore passes its environment through :func:`child_env`,
which puts the root of this checkout first on ``PYTHONPATH``. Children of
children inherit the variable, and the entry scripts also put their own root
first on ``sys.path`` before they import the packages. This module uses the
standard library only.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _same_path(left: str, right: str) -> bool:
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def pythonpath_with_root(
    existing: Optional[str],
    root: Union[str, Path, None] = None,
) -> str:
    """Return ``existing`` with ``root`` as its first entry.

    The other entries keep their order. A value that already starts with
    ``root`` is returned unchanged, so repeated calls (children of children)
    do not grow the variable.
    """

    root_text = str(Path(root).resolve()) if root is not None else str(PROJECT_ROOT)
    if not existing:
        return root_text
    first = existing.split(os.pathsep, 1)[0]
    if first and _same_path(first, root_text):
        return existing
    return root_text + os.pathsep + existing


def child_env(
    base: Optional[Mapping[str, str]] = None,
    *,
    root: Union[str, Path, None] = None,
) -> dict[str, str]:
    """Return a copy of ``base`` (default: ``os.environ``) for a Python child.

    ``PYTHONPATH`` begins with the root of this checkout (or ``root``), and any
    entries it had before follow. Nothing else is changed.
    """

    env = dict(os.environ if base is None else base)
    env["PYTHONPATH"] = pythonpath_with_root(env.get("PYTHONPATH"), root)
    return env
