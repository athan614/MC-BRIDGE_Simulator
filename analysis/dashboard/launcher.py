"""Start the Streamlit dashboard with a predictable local runtime.

The launcher handles interpreter selection, encoding, and network-bind policy;
``app.py`` remains concerned with dashboard behavior. Deployment wrappers should
call this module rather than bypassing these startup checks.
"""

from __future__ import annotations

if not __package__:  # Run by path: this checkout goes first on the import path.
    import sys
    from pathlib import Path
    _CHECKOUT_ROOT = str(next(p for p in Path(__file__).resolve().parents if (p / "analysis" / "__init__.py").is_file()))
    if sys.path[:1] != [_CHECKOUT_ROOT]:
        sys.path.insert(0, _CHECKOUT_ROOT)

import importlib
import importlib.util
import ipaddress
import os
from pathlib import Path
import subprocess
import sys
import warnings

from analysis.common.child_process import child_env
from mc_bridge import __version__


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _local_python(root: Path) -> Path | None:
    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    executable = "python.exe" if os.name == "nt" else "python"
    for env_dir in (".venv", "venv"):
        candidate = root / env_dir / scripts_dir / executable
        if candidate.exists():
            return candidate
    return None


def _maybe_reexec_local_venv(root: Path) -> int | None:
    if os.environ.get("MCVD_DASHBOARD_REEXEC") == "1":
        return None

    local_python = _local_python(root)
    if local_python is None:
        return None

    try:
        same_interpreter = local_python.resolve() == Path(sys.executable).resolve()
    except OSError:
        same_interpreter = False

    if same_interpreter:
        return None

    env = child_env(os.environ.copy(), root=root)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["MCVD_DASHBOARD_REEXEC"] = "1"
    command = [str(local_python), "-m", "analysis.dashboard.launcher", *sys.argv[1:]]
    return subprocess.call(command, cwd=root, env=env)


def _disable_unused_streamlit_auth() -> None:
    if _streamlit_auth_enabled():
        return

    def _auth_disabled() -> bool:
        return False

    for module_name in ("streamlit.auth_util", "streamlit.web.server.server"):
        try:
            module = importlib.import_module(module_name)
        except (ImportError, AttributeError):
            continue
        if hasattr(module, "is_authlib_installed"):
            setattr(module, "is_authlib_installed", _auth_disabled)


def _install_warning_filters() -> None:
    warnings.filterwarnings(
        "ignore",
        message=r"authlib\.jose module is deprecated, please use joserfc instead\.",
        category=DeprecationWarning,
        module=r"authlib(\.|$)",
    )


def _configure_utf8_stdio() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _has_streamlit_server_address(args: list[str]) -> bool:
    for index, arg in enumerate(args):
        if arg == "--server.address":
            return index + 1 < len(args)
        if arg.startswith("--server.address="):
            return True
    return False


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _streamlit_auth_enabled() -> bool:
    return _truthy_env("MCVD_ENABLE_STREAMLIT_AUTH")


def _trusted_proxy_auth_enabled() -> bool:
    return _truthy_env("MCVD_TRUSTED_PROXY_AUTH")


def _remote_dashboard_enabled() -> bool:
    return _truthy_env("MCVD_DASHBOARD_REMOTE")


def _streamlit_server_address(args: list[str]) -> str | None:
    for index, arg in enumerate(args):
        if arg == "--server.address" and index + 1 < len(args):
            return str(args[index + 1]).strip()
        if arg.startswith("--server.address="):
            return arg.split("=", 1)[1].strip()
    return None


def _server_address_is_loopback(address: str | None) -> bool:
    normalized = str(address or "").strip().strip("[]").lower()
    if not normalized:
        return False
    if normalized in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _validate_streamlit_server_address(args: list[str]) -> None:
    address = _streamlit_server_address(args)
    if address is None or _server_address_is_loopback(address):
        return
    if _remote_dashboard_enabled() and _trusted_proxy_auth_enabled():
        return
    raise ValueError(
        "Refused to bind the MC-BRIDGE control panel to a non-loopback address "
        f"({address!r}) without an explicit trusted-proxy authentication assertion. Use localhost "
        "or 127.0.0.1 "
        "for local access, or set MCVD_DASHBOARD_REMOTE=1 and MCVD_TRUSTED_PROXY_AUTH=1 only when a "
        "reverse proxy or lab gateway enforces real authentication before Streamlit."
    )


def _streamlit_args_with_loopback_default(args: list[str]) -> list[str]:
    if _has_streamlit_server_address(args):
        resolved = list(args)
    else:
        resolved = ["--server.address=localhost", *args]
    _validate_streamlit_server_address(resolved)
    return resolved


def _safe_streamlit_args_with_loopback_default(args: list[str]) -> tuple[list[str] | None, str | None]:
    try:
        return _streamlit_args_with_loopback_default(args), None
    except ValueError as exc:
        return None, str(exc)


def main() -> int:
    """Validate the runtime and delegate execution to Streamlit's CLI."""
    if "--version" in sys.argv[1:]:
        print(f"MC-BRIDGE {__version__}")
        return 0

    root = _repo_root()
    reexec_code = _maybe_reexec_local_venv(root)
    if reexec_code is not None:
        return reexec_code

    if sys.version_info < (3, 11) or sys.version_info >= (3, 14):
        print(
            "The MC-BRIDGE control panel requires Python >=3.11,<3.14. "
            "Create a local Python 3.11, 3.12, or 3.13 environment before launching."
        )
        return 1

    if importlib.util.find_spec("streamlit") is None:
        print(
            "Streamlit is not installed. Create a local UI environment with: "
            "python setup_env.py --extras ui --editable "
            "(or install into the current environment with: pip install -e \".[ui]\")"
        )
        return 1

    _configure_utf8_stdio()
    _install_warning_filters()
    _disable_unused_streamlit_auth()

    from streamlit.web import cli as streamlit_cli

    app_path = Path(__file__).with_name("app.py")
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    original_argv = sys.argv[:]
    streamlit_args, address_error = _safe_streamlit_args_with_loopback_default(original_argv[1:])
    if address_error is not None:
        print(address_error, file=sys.stderr)
        return 2
    original_cwd = Path.cwd()
    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        *(streamlit_args or []),
    ]
    try:
        os.chdir(root)
        streamlit_cli.main(prog_name="streamlit", standalone_mode=False)
    except SystemExit as exc:
        code = exc.code
        if isinstance(code, int):
            return code
        return 1 if code else 0
    finally:
        sys.argv = original_argv
        os.chdir(original_cwd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
