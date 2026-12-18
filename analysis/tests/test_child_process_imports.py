"""Python children and entry scripts import the checkout they belong to.

The runners start their stages, studies and figure scripts as Python scripts
by path. For such a process Python puts the script's folder first on the import
path, so another copy of ``analysis``, ``src`` or ``mc_bridge`` that the
interpreter can reach (an editable install of another checkout, a ``.pth``
file, a ``PYTHONPATH`` entry) could be imported instead of this checkout.

These tests put a decoy folder first on ``PYTHONPATH``. Its packages record a
marker and refuse to import. Every child started by the tool, and every entry
script run by path, must still import this checkout. The commands used are
harmless: a probe that imports ``analysis`` and locates the other packages,
``--help``, or a probe that stops each entry script at its first import of a
project package.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROJECT_PACKAGES = ("analysis", "src", "mc_bridge")
DECOY_MARKER = "decoy_imported.txt"

DECOY_INIT = """\
import pathlib
with (pathlib.Path(__file__).resolve().parents[1] / "decoy_imported.txt").open("a", encoding="utf-8") as _handle:
    _handle.write(__name__ + "\\n")
raise ImportError("decoy package " + __name__ + " was imported instead of the checkout")
"""

# Imports ``analysis`` and writes where the three packages come from (argument 1).
IMPORT_PROBE = """import importlib.util
import json
import sys
import analysis
origins = {name: importlib.util.find_spec(name).origin for name in ("src", "mc_bridge")}
origins["analysis"] = analysis.__file__
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(origins, handle)
"""

# Runs each entry script (arguments 2...) the way ``python <script>`` does: the
# script's folder first on the import path and ``__package__`` unset. At the
# script's first import of a project package it records the file that the
# import would load and stops the script; nothing of the package is loaded and
# the script's ``__main__`` block never runs. Results go to argument 1.
FIRST_IMPORT_PROBE = """import importlib.machinery
import json
import os
import runpy
import sys

out, scripts = sys.argv[1], sys.argv[2:]
initial_path = list(sys.path)


class _Stop(BaseException):
    pass


class _FirstProjectImport:
    def find_spec(self, name, path=None, target=None):
        if name not in ("analysis", "src", "mc_bridge"):
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, sys.path)
        raise _Stop({"name": name, "origin": spec.origin if spec else None})


sys.meta_path.insert(0, _FirstProjectImport())
results = {}
for script in scripts:
    sys.path[:] = [os.path.dirname(os.path.abspath(script))] + initial_path[1:]
    sys.argv = [script]
    try:
        runpy.run_path(script, run_name="__entry_probe__")
        results[script] = {"error": "no import of a project package"}
    except _Stop as stop:
        results[script] = stop.args[0]
    except Exception as exc:
        results[script] = {"error": type(exc).__name__ + ": " + str(exc)}
with open(out, "w", encoding="utf-8") as handle:
    json.dump(results, handle)
"""

ENTRY_BLOCK = (
    "if not __package__:  # Run by path: this checkout goes first on the import path.\n"
    "    import sys\n"
    "    from pathlib import Path\n"
    "    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents"
    " if (p / \"analysis\" / \"__init__.py\").is_file()))\n"
    "    if sys.path[:1] != [_CHECKOUT_ROOT]:\n"
    "        sys.path.insert(0, _CHECKOUT_ROOT)\n"
)

# Modules with a ``__main__`` block that the tool never runs by path (they are
# started with ``-m`` or through the stage registry).
ENTRY_SCRIPTS_WITHOUT_BLOCK: set[str] = set()

# Scripts that the runners start by path and whose argument parsing comes
# before any work, so ``--help`` is a harmless end-to-end check.
HELP_SCRIPTS = (
    "analysis/run_final_analysis.py",
    "analysis/run_pipeline.py",
)


def _under(path: str | os.PathLike[str], root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _make_decoy(folder: Path) -> Path:
    for name in PROJECT_PACKAGES:
        package = folder / name
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(DECOY_INIT, encoding="utf-8")
    return folder


def _clean_env(pythonpath: str) -> dict[str, str]:
    """The test environment with only ``pythonpath`` on PYTHONPATH and no run links."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("MCVD_", "MC_BRIDGE_")) and key != "PYTHONPATH"
    }
    env["PYTHONPATH"] = pythonpath
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"
    return env


@pytest.fixture
def decoy(tmp_path: Path) -> Path:
    return _make_decoy(tmp_path / "decoy")


@pytest.fixture
def decoy_first(monkeypatch: pytest.MonkeyPatch, decoy: Path) -> Iterator[Path]:
    """Make the decoy the only PYTHONPATH entry of this process's environment."""
    for key in list(os.environ):
        if key.startswith(("MCVD_", "MC_BRIDGE_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PYTHONPATH", str(decoy))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    yield decoy


@pytest.fixture
def import_probe(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "probe"
    folder.mkdir()
    script = folder / "import_probe.py"
    script.write_text(IMPORT_PROBE, encoding="utf-8")
    return script, folder / "imported_from.json"


def _assert_probe_imported_checkout(rc: int, out: Path, decoy: Path) -> None:
    assert not (decoy / DECOY_MARKER).exists(), (decoy / DECOY_MARKER).read_text(encoding="utf-8")
    assert rc == 0
    origins = json.loads(out.read_text(encoding="utf-8"))
    for name in PROJECT_PACKAGES:
        assert _under(origins[name], ROOT), f"{name} imported from {origins[name]}"


# (i) The helper -------------------------------------------------------------


def test_child_env_puts_this_checkout_first_and_keeps_the_rest() -> None:
    from analysis.common.child_process import PROJECT_ROOT, child_env, pythonpath_with_root

    assert PROJECT_ROOT == ROOT
    other = os.pathsep.join(["first_entry", "second_entry"])
    base = {"PYTHONPATH": other, "KEEP": "yes"}
    env = child_env(base)

    assert env["PYTHONPATH"].split(os.pathsep) == [str(ROOT), "first_entry", "second_entry"]
    assert env["KEEP"] == "yes"
    assert base == {"PYTHONPATH": other, "KEEP": "yes"}
    assert child_env(env) == env
    assert child_env({})["PYTHONPATH"] == str(ROOT)
    assert child_env({"PYTHONPATH": ""})["PYTHONPATH"] == str(ROOT)
    assert pythonpath_with_root(str(ROOT) + os.pathsep + "x") == str(ROOT) + os.pathsep + "x"
    assert pythonpath_with_root("x", root=ROOT / "analysis").split(os.pathsep) == [str(ROOT / "analysis"), "x"]


def test_child_env_defaults_to_the_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from analysis.common.child_process import child_env

    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    monkeypatch.setenv("CHILD_ENV_SENTINEL", "1")
    env = child_env()
    assert env["PYTHONPATH"].split(os.pathsep) == [str(ROOT), "elsewhere"]
    assert env["CHILD_ENV_SENTINEL"] == "1"
    assert os.environ["PYTHONPATH"] == "elsewhere"


# (ii) Children started by the tool --------------------------------------------


def test_stage_script_runner_child_imports_this_checkout(decoy_first: Path, import_probe) -> None:
    from analysis.stages import shared

    script, out = import_probe
    rc = shared._run_script(str(script), [str(out)])
    _assert_probe_imported_checkout(rc, out, decoy_first)


def test_stage_script_runner_starts_entry_script_from_this_checkout(decoy_first: Path) -> None:
    from analysis.stages import shared

    rc = shared._run_script("run_core_stages.py", ["--help"])
    assert not (decoy_first / DECOY_MARKER).exists(), (decoy_first / DECOY_MARKER).read_text(encoding="utf-8")
    assert rc == 0


def test_master_runner_child_imports_this_checkout(decoy_first: Path, import_probe) -> None:
    from analysis import run_master

    script, out = import_probe
    rc = run_master._run([sys.executable, "-u", str(script), str(out)])
    _assert_probe_imported_checkout(rc, out, decoy_first)


def test_master_runner_tracked_child_env_imports_this_checkout(decoy_first: Path, import_probe) -> None:
    from analysis import run_master

    env = run_master._tracked_child_env(argparse.Namespace(no_transcript=True))
    entries = env["PYTHONPATH"].split(os.pathsep)
    assert entries[0] == str(ROOT)
    assert entries[1:] == [str(decoy_first)]
    assert env["PYTHONUTF8"] == "1"

    script, out = import_probe
    # Same command shape, working directory and environment as _run_tracked.
    proc = subprocess.run([sys.executable, "-u", str(script), str(out)], cwd=run_master.project_root, env=env)
    _assert_probe_imported_checkout(proc.returncode, out, decoy_first)


def test_dashboard_run_child_imports_this_checkout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    decoy_first: Path,
    import_probe,
) -> None:
    from analysis.dashboard import process
    from analysis.dashboard.process import LaunchSpec

    run_state_dir = tmp_path / "results" / "dashboard" / "state"
    monkeypatch.setattr(process, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(process, "RUN_STATE_DIR", run_state_dir)
    monkeypatch.setattr(process, "DASHBOARD_SESSION_DIR", run_state_dir / "sessions")
    monkeypatch.setattr(process, "LAUNCH_DETAIL_BLOB_DIR", run_state_dir / "launch_blobs")
    monkeypatch.setattr(process, "ACTIVE_RUN_MANIFEST", run_state_dir / "active_run.json")
    monkeypatch.setattr(process, "ACTIVE_RUN_LOCK", run_state_dir / "active_run.lock")
    monkeypatch.setattr(process, "LOGS_DIR", tmp_path / "results" / "logs")
    monkeypatch.setattr(process, "_capture_process_create_time", lambda pid: 123.0)
    monkeypatch.setattr(process, "active_run_is_running", lambda active_run: True)
    captured: dict[str, object] = {}

    class FakePopen:
        pid = 4321

        def __init__(self, command, **kwargs):
            captured["command"] = list(command)
            captured["kwargs"] = kwargs

    with monkeypatch.context() as patch:
        patch.setattr(process.subprocess, "Popen", FakePopen)
        process.launch_background_process(LaunchSpec(stage_ids=(1,), modes=("MoSK",), max_workers=1))

    command = captured["command"]
    kwargs = captured["kwargs"]
    assert isinstance(command, list) and command[0] == sys.executable
    assert isinstance(kwargs, dict)
    env = kwargs["env"]
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(ROOT)

    script, out = import_probe
    proc = subprocess.run([sys.executable, "-u", str(script), str(out)], cwd=kwargs["cwd"], env=env)
    _assert_probe_imported_checkout(proc.returncode, out, decoy_first)


def test_dashboard_launcher_reexec_child_imports_this_checkout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    decoy_first: Path,
    import_probe,
) -> None:
    from analysis.dashboard import launcher

    other_python = tmp_path / "venv" / "python.exe"
    monkeypatch.delenv("MCVD_DASHBOARD_REEXEC", raising=False)
    monkeypatch.setattr(launcher, "_local_python", lambda root: other_python)
    captured: dict[str, object] = {}

    def fake_call(command, **kwargs):
        captured["command"] = list(command)
        captured["kwargs"] = kwargs
        return 0

    with monkeypatch.context() as patch:
        patch.setattr(launcher.subprocess, "call", fake_call)
        assert launcher._maybe_reexec_local_venv(ROOT) == 0

    command = captured["command"]
    kwargs = captured["kwargs"]
    assert isinstance(command, list) and command[:3] == [str(other_python), "-m", "analysis.dashboard.launcher"]
    assert isinstance(kwargs, dict)
    env = kwargs["env"]
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(ROOT)

    script, out = import_probe
    proc = subprocess.run([sys.executable, "-u", str(script), str(out)], cwd=kwargs["cwd"], env=env)
    _assert_probe_imported_checkout(proc.returncode, out, decoy_first)


# (iii) Entry scripts run by path, without the helper ------------------------------


def _entry_scripts() -> list[str]:
    found = []
    for path in sorted((ROOT / "analysis").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if "/tests/" in f"/{rel}" or "__pycache__" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r"^if __name__ == ['\"]__main__['\"]:", text, re.M):
            found.append(rel)
    return found


ENTRY_SCRIPTS = [rel for rel in _entry_scripts() if rel not in ENTRY_SCRIPTS_WITHOUT_BLOCK]


def test_entry_script_inventory_is_complete() -> None:
    assert set(HELP_SCRIPTS) <= set(ENTRY_SCRIPTS)
    assert ENTRY_SCRIPTS_WITHOUT_BLOCK <= set(_entry_scripts())
    assert "analysis/run_master.py" in ENTRY_SCRIPTS
    assert "analysis/dashboard/app.py" in ENTRY_SCRIPTS


@pytest.mark.parametrize("rel", ENTRY_SCRIPTS)
def test_entry_script_puts_its_checkout_first_before_project_imports(rel: str) -> None:
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert ENTRY_BLOCK in text, f"{rel} lacks the run-by-path block"
    first_import = re.search(r"^\s*(?:from|import)\s+(?:analysis|src|mc_bridge)\b", text, re.M)
    assert first_import is not None
    assert text.index(ENTRY_BLOCK) < first_import.start()


@pytest.fixture(scope="module")
def entry_probe_results(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, dict], Path]:
    folder = tmp_path_factory.mktemp("entry_probe")
    decoy = _make_decoy(folder / "decoy")
    out = folder / "first_imports.json"
    proc = subprocess.run(
        [sys.executable, "-u", "-c", FIRST_IMPORT_PROBE, str(out), *(str(ROOT / rel) for rel in ENTRY_SCRIPTS)],
        cwd=ROOT,
        env=_clean_env(str(decoy)),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    assert proc.returncode == 0 and out.exists(), proc.stdout + proc.stderr
    results = json.loads(out.read_text(encoding="utf-8"))
    return {Path(script).resolve().relative_to(ROOT.resolve()).as_posix(): record for script, record in results.items()}, decoy


@pytest.mark.parametrize("rel", ENTRY_SCRIPTS)
def test_entry_script_run_by_path_imports_its_checkout(rel: str, entry_probe_results) -> None:
    results, decoy = entry_probe_results
    record = results[rel]
    if "error" in record:
        missing = re.search(r"No module named '([^'.]+)", record["error"])
        if missing and missing.group(1) not in PROJECT_PACKAGES:
            pytest.skip(f"{rel}: optional dependency {missing.group(1)} is not installed")
        pytest.fail(f"{rel}: {record['error']}")
    assert record["origin"] is not None
    assert _under(record["origin"], ROOT), f"{rel}: {record['name']} would come from {record['origin']}"
    assert not _under(record["origin"], decoy)
    assert not (decoy / DECOY_MARKER).exists()


@pytest.mark.parametrize("rel", HELP_SCRIPTS)
def test_runner_script_help_by_path_uses_its_checkout(rel: str, decoy: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-u", str(ROOT / rel), "--help"],
        cwd=ROOT,
        env=_clean_env(str(decoy)),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert not (decoy / DECOY_MARKER).exists(), (decoy / DECOY_MARKER).read_text(encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout


# (iv) Every launch site goes through the helper ---------------------------------

SUBPROCESS_LAUNCHERS = {"Popen", "call", "run", "check_call", "check_output", "getoutput", "getstatusoutput"}
OS_LAUNCHERS = {
    "system", "popen", "startfile", "posix_spawn", "posix_spawnp",
    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
}

# Launch sites that start Python children: each must pass an environment built
# by ``child_env`` (directly or through a function that calls it).
PYTHON_CHILD_SITES = {
    ("analysis/run_master.py", "_run"),
    ("analysis/run_master.py", "main._run_tracked"),
    ("analysis/stages/shared.py", "_run_script"),
    ("analysis/dashboard/process.py", "launch_background_process"),
    ("analysis/dashboard/launcher.py", "_maybe_reexec_local_venv"),
}

# Launch sites whose child does not import the project packages.
OTHER_CHILD_SITES = {
    ("analysis/run_master.py", "main.SleepInhibitor.__enter__"): "caffeinate or systemd-inhibit",
    ("analysis/core_analysis_backend.py", "SleepInhibitor.__enter__"): "caffeinate or systemd-inhibit",
    ("setup_env.py", "run"): "venv and pip, before the project is installed",
}


def _shipped_python_files() -> Iterator[Path]:
    yield from sorted(ROOT.glob("*.py"))
    for top in ("analysis", "src", "mc_bridge", "tools", "examples"):
        for path in sorted((ROOT / top).rglob("*.py")):
            if any(part in {"tests", "__pycache__"} for part in path.relative_to(ROOT).parts):
                continue
            yield path


class _LaunchFinder(ast.NodeVisitor):
    def __init__(self) -> None:
        self.scope: list[str] = []
        self.functions: list[ast.AST] = []
        self.sites: list[tuple[str, ast.Call, ast.AST | None]] = []
        self.imported: list[str] = []

    def _visit_scope(self, node) -> None:
        self.scope.append(node.name)
        is_function = not isinstance(node, ast.ClassDef)
        if is_function:
            self.functions.append(node)
        self.generic_visit(node)
        if is_function:
            self.functions.pop()
        self.scope.pop()

    visit_FunctionDef = _visit_scope
    visit_AsyncFunctionDef = _visit_scope
    visit_ClassDef = _visit_scope

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module in {"subprocess", "os", "asyncio"}:
            names = {alias.name for alias in node.names}
            launch = names & (SUBPROCESS_LAUNCHERS | OS_LAUNCHERS | {"create_subprocess_exec", "create_subprocess_shell"})
            if node.module == "os":
                launch &= OS_LAUNCHERS
            if launch:
                self.imported.append(f"from {node.module} import {', '.join(sorted(launch))}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            owner, attr = func.value.id, func.attr
            if (
                (owner == "subprocess" and attr in SUBPROCESS_LAUNCHERS)
                or (owner == "os" and attr in OS_LAUNCHERS)
                or (owner == "asyncio" and attr.startswith("create_subprocess"))
            ):
                function = self.functions[-1] if self.functions else None
                self.sites.append((".".join(self.scope) or "<module>", node, function))
        self.generic_visit(node)


def _called_names(node: ast.AST) -> set[str]:
    names = set()
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            if isinstance(call.func, ast.Name):
                names.add(call.func.id)
            elif isinstance(call.func, ast.Attribute):
                names.add(call.func.attr)
    return names


@lru_cache(maxsize=1)
def _launch_sites() -> tuple[dict[tuple[str, str], list[ast.Call]], dict[tuple[str, str], bool], list[str]]:
    """Map (file, enclosing scope) to its launch calls and to whether the
    enclosing function calls ``child_env`` (directly, or through a function of
    the same module that calls it)."""
    sites: dict[tuple[str, str], list[ast.Call]] = {}
    uses_helper: dict[tuple[str, str], bool] = {}
    direct_imports: list[str] = []
    for path in _shipped_python_files():
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        finder = _LaunchFinder()
        finder.visit(tree)
        direct_imports.extend(f"{rel}: {line}" for line in finder.imported)
        wrappers = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and "child_env" in _called_names(node)
        }
        for scope, call, function in finder.sites:
            sites.setdefault((rel, scope), []).append(call)
            called = _called_names(function) if function is not None else set()
            uses_helper[(rel, scope)] = bool(called & ({"child_env"} | wrappers))
    return sites, uses_helper, direct_imports


def test_every_child_process_launch_site_is_known() -> None:
    sites, _uses_helper, direct_imports = _launch_sites()
    assert not direct_imports, "launch functions imported by name hide launch sites: " + "; ".join(direct_imports)
    expected = PYTHON_CHILD_SITES | set(OTHER_CHILD_SITES)
    new_sites = sorted(set(sites) - expected)
    gone_sites = sorted(expected - set(sites))
    assert not new_sites, (
        "New child-process launch site(s). A Python child must get its environment from "
        "analysis.common.child_process.child_env; add the site to PYTHON_CHILD_SITES "
        f"(or, for a child that is not Python, to OTHER_CHILD_SITES): {new_sites}"
    )
    assert not gone_sites, f"Listed launch site(s) no longer found: {gone_sites}"


@pytest.mark.parametrize("site", sorted(PYTHON_CHILD_SITES), ids=lambda site: f"{Path(site[0]).name}-{site[1]}")
def test_python_child_launch_site_uses_the_helper(site: tuple[str, str]) -> None:
    sites, uses_helper, _direct = _launch_sites()
    assert uses_helper[site], f"{site} does not build its environment with child_env"
    for call in sites[site]:
        keywords = {kw.arg for kw in call.keywords}
        assert "env" in keywords or None in keywords, f"{site}: launch call without env"
