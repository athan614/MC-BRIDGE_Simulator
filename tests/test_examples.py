"""Run the shipped examples in-process and check the lines they print."""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest

from mc_bridge import __version__

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE_NAMES = ("quickstart.py", "engine_options.py")
PROJECT_PACKAGES = ("analysis", "src", "mc_bridge")


def _run_example(name: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> list[str]:
    # The example may put this checkout first on the import path; keep that local to the test.
    monkeypatch.setattr(sys, "path", list(sys.path))
    runpy.run_path(str(EXAMPLES / name), run_name="__main__")
    return capsys.readouterr().out.splitlines()


def test_quickstart_prints_the_version_and_an_error_free_sequence(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run_example("quickstart.py", capsys, monkeypatch) == [
        f"MC-BRIDGE {__version__}",
        "mode=MoSK symbols=8 SER=0",
    ]


def test_engine_options_example_reports_the_settings_it_ran_with(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run_example("engine_options.py", capsys, monkeypatch) == [
        f"MC-BRIDGE {__version__}",
        "mode=MoSK boundary=reflecting_plane",
        "symbols=10 warmup=2 scored=8 SER=0",
        "window anchor=offset start=12 s end=48 s length=36 s",
    ]


def test_documented_example_output_matches_the_examples() -> None:
    root = EXAMPLES.parent
    expected = "\n".join(
        [
            f"MC-BRIDGE {__version__}",
            "mode=MoSK boundary=reflecting_plane",
            "symbols=10 warmup=2 scored=8 SER=0",
            "window anchor=offset start=12 s end=48 s length=36 s",
        ]
    )
    for document in ("README.md", "docs/USER_MANUAL.md"):
        text = (root / document).read_text(encoding="utf-8")
        assert f"```text\n{expected}\n```" in text, document
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert f"```text\nMC-BRIDGE {__version__}\nmode=MoSK symbols=8 SER=0\n```" in readme


# Run by path, a script has its own folder first on the import path, so an
# example could import another copy of the packages that the interpreter can
# reach. The probe below runs each script as ``python <script>`` does and stops
# it at its first import of a project package, recording the file that import
# would load; nothing of the package is loaded.
FIRST_IMPORT_PROBE = """import importlib.machinery
import json
import os
import runpy
import sys

out, script = sys.argv[1], sys.argv[2]


class _Stop(BaseException):
    pass


class _FirstProjectImport:
    def find_spec(self, name, path=None, target=None):
        if name not in ("analysis", "src", "mc_bridge"):
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, sys.path)
        raise _Stop({"name": name, "origin": spec.origin if spec else None})


sys.meta_path.insert(0, _FirstProjectImport())
sys.path[0] = os.path.dirname(os.path.abspath(script))
sys.argv = [script]
try:
    runpy.run_path(script, run_name="__example_probe__")
    result = {"error": "no import of a project package"}
except _Stop as stop:
    result = stop.args[0]
with open(out, "w", encoding="utf-8") as handle:
    json.dump(result, handle)
"""

DECOY_INIT = 'raise ImportError("decoy package " + __name__ + " was imported instead of the checkout")\n'


def _under(path: str | None, root: Path) -> bool:
    if path is None:
        return False
    try:
        Path(path).resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _first_import_origin(script: Path, tmp_path: Path) -> tuple[dict, Path]:
    decoy = tmp_path / "decoy"
    for name in PROJECT_PACKAGES:
        (decoy / name).mkdir(parents=True, exist_ok=True)
        (decoy / name / "__init__.py").write_text(DECOY_INIT, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith(("MCVD_", "MC_BRIDGE_"))}
    env["PYTHONPATH"] = str(decoy)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    out = tmp_path / "first_import.json"
    proc = subprocess.run(
        [sys.executable, "-c", FIRST_IMPORT_PROBE, str(out), str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert proc.returncode == 0 and out.exists(), proc.stdout + proc.stderr
    return json.loads(out.read_text(encoding="utf-8")), decoy


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_run_by_path_imports_its_checkout(name: str, tmp_path: Path) -> None:
    record, decoy = _first_import_origin(EXAMPLES / name, tmp_path)

    assert "error" not in record, record
    assert _under(record["origin"], EXAMPLES.parent), record
    assert not _under(record["origin"], decoy)


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_copied_outside_a_checkout_keeps_the_import_path(name: str, tmp_path: Path) -> None:
    copy = tmp_path / "elsewhere" / name
    copy.parent.mkdir()
    shutil.copy2(EXAMPLES / name, copy)

    record, decoy = _first_import_origin(copy, tmp_path)

    # Nothing was put in front of PYTHONPATH, which here holds only the decoy.
    assert "error" not in record, record
    assert _under(record["origin"], decoy), record


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_checks_its_checkout_before_the_first_project_import(name: str) -> None:
    text = (EXAMPLES / name).read_text(encoding="utf-8")
    block = text.index("for _parent in Path(__file__).resolve().parents:")
    first_import = min(text.index(f"\nfrom {package}") for package in PROJECT_PACKAGES)

    assert block < first_import
