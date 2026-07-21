"""Tests for reproducible environment setup command construction."""

from __future__ import annotations

import setup_env
import setup_project


def test_setup_env_python_version_gate_matches_project_metadata() -> None:
    assert setup_env.SUPPORTED_PYTHON == ">=3.11,<3.14"
    assert setup_env._python_supported((3, 11, 0))
    assert setup_env._python_supported((3, 12, 9))
    assert setup_env._python_supported((3, 13, 1))
    assert not setup_env._python_supported((3, 10, 13))
    assert not setup_env._python_supported((3, 14, 0))


def test_setup_project_python_version_gate_matches_project_metadata() -> None:
    assert setup_project.SUPPORTED_PYTHON == ">=3.11,<3.14"
    assert setup_project._python_supported((3, 11, 0))
    assert setup_project._python_supported((3, 12, 9))
    assert setup_project._python_supported((3, 13, 1))
    assert not setup_project._python_supported((3, 10, 13))
    assert not setup_project._python_supported((3, 14, 0))
