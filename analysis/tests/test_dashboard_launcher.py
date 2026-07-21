"""Tests for the MC-BRIDGE dashboard launcher and loopback security defaults."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis.dashboard import launcher


def test_disable_unused_streamlit_auth_ignores_missing_private_modules(monkeypatch) -> None:
    def missing_module(_name: str):
        raise ImportError("missing")

    monkeypatch.delenv("MCVD_ENABLE_STREAMLIT_AUTH", raising=False)
    monkeypatch.setattr(launcher.importlib, "import_module", missing_module)

    launcher._disable_unused_streamlit_auth()


def test_disable_unused_streamlit_auth_patches_available_modules(monkeypatch) -> None:
    modules = {
        "streamlit.auth_util": SimpleNamespace(is_authlib_installed=lambda: True),
        "streamlit.web.server.server": SimpleNamespace(is_authlib_installed=lambda: True),
    }

    monkeypatch.delenv("MCVD_ENABLE_STREAMLIT_AUTH", raising=False)
    monkeypatch.setattr(launcher.importlib, "import_module", lambda name: modules[name])

    launcher._disable_unused_streamlit_auth()

    assert modules["streamlit.auth_util"].is_authlib_installed() is False
    assert modules["streamlit.web.server.server"].is_authlib_installed() is False


def test_disable_unused_streamlit_auth_respects_explicit_enable(monkeypatch) -> None:
    calls: list[str] = []

    monkeypatch.setenv("MCVD_ENABLE_STREAMLIT_AUTH", "1")
    monkeypatch.setattr(launcher.importlib, "import_module", lambda name: calls.append(name))

    launcher._disable_unused_streamlit_auth()

    assert calls == []


def test_streamlit_args_default_to_loopback() -> None:
    args = launcher._streamlit_args_with_loopback_default(["--server.port=8508"])

    assert args[0] == "--server.address=localhost"
    assert "--server.port=8508" in args


def test_readme_prefers_dashboard_launcher_for_source_tree_launch() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")

    assert "python -m analysis.dashboard.launcher" in readme
    assert "The launcher binds to loopback by default" in readme
    assert "[SECURITY.md](SECURITY.md)" in readme
    assert "python -m streamlit run analysis/dashboard/app.py" not in readme


def test_streamlit_args_preserve_explicit_loopback_server_address() -> None:
    equals_args = launcher._streamlit_args_with_loopback_default(["--server.address=127.0.0.1"])
    split_args = launcher._streamlit_args_with_loopback_default(["--server.address", "localhost"])

    assert equals_args == ["--server.address=127.0.0.1"]
    assert split_args == ["--server.address", "localhost"]


def test_streamlit_args_reject_non_loopback_address_without_auth(monkeypatch) -> None:
    monkeypatch.delenv("MCVD_DASHBOARD_REMOTE", raising=False)
    monkeypatch.delenv("MCVD_ENABLE_STREAMLIT_AUTH", raising=False)
    monkeypatch.delenv("MCVD_TRUSTED_PROXY_AUTH", raising=False)

    with pytest.raises(ValueError, match="non-loopback"):
        launcher._streamlit_args_with_loopback_default(["--server.address=0.0.0.0"])


def test_streamlit_args_reject_non_loopback_address_with_streamlit_auth_only(monkeypatch) -> None:
    monkeypatch.setenv("MCVD_DASHBOARD_REMOTE", "1")
    monkeypatch.setenv("MCVD_ENABLE_STREAMLIT_AUTH", "1")
    monkeypatch.delenv("MCVD_TRUSTED_PROXY_AUTH", raising=False)

    with pytest.raises(ValueError, match="trusted-proxy"):
        launcher._streamlit_args_with_loopback_default(["--server.address=0.0.0.0"])


def test_streamlit_args_allow_non_loopback_address_when_trusted_proxy_auth_enabled(monkeypatch) -> None:
    monkeypatch.setenv("MCVD_DASHBOARD_REMOTE", "1")
    monkeypatch.setenv("MCVD_TRUSTED_PROXY_AUTH", "1")

    args = launcher._streamlit_args_with_loopback_default(["--server.address", "0.0.0.0"])

    assert args == ["--server.address", "0.0.0.0"]


def test_batch_launcher_py311_branch_checks_version_range_and_streamlit() -> None:
    launcher_script = Path("Launch_MC-BRIDGE.bat").read_text(encoding="utf-8")
    py311_probe = next(
        line.strip()
        for line in launcher_script.splitlines()
        if line.strip().startswith("py -3.11 -c ")
    )

    assert "sys.version_info >= (3, 11)" in py311_probe
    assert "sys.version_info < (3, 14)" in py311_probe
    assert "importlib.util.find_spec('streamlit') is not None" in py311_probe
    assert launcher_script.index("py -3.11 -c ") < launcher_script.index("py -3.11 -m analysis.dashboard.launcher")


def test_batch_launcher_probes_all_supported_py_launcher_minors_before_generic_py() -> None:
    launcher_script = Path("Launch_MC-BRIDGE.bat").read_text(encoding="utf-8")

    for version in ("3.13", "3.12", "3.11"):
        assert f"py -{version} -c " in launcher_script
        assert f"py -{version} -m analysis.dashboard.launcher" in launcher_script

    assert launcher_script.index("py -3.13 -c ") < launcher_script.index("py -3.12 -c ")
    assert launcher_script.index("py -3.12 -c ") < launcher_script.index("py -3.11 -c ")
    assert launcher_script.index("py -3.11 -c ") < launcher_script.index("py -3 -c ")
