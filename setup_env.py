#!/usr/bin/env python3
"""
Create a local virtual environment and install project dependencies.

By default the script installs the latest versions declared in `requirements.in`.
Use `--use-freeze` to install the fully resolved snapshot in
`requirements.lock.txt`.

Examples
--------
# install latest + dev extras, then editable package
python setup_env.py --extras dev --editable

# install latest + dashboard UI + dev extras, then editable package
python setup_env.py --extras ui,dev --editable

# install the frozen snapshot
python setup_env.py --use-freeze --editable

# specify a custom environment location
python setup_env.py --env .venv-mcbridge
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_PYTHON = (3, 11)
MAX_PYTHON = (3, 14)
SUPPORTED_PYTHON = ">=3.11,<3.14"


def _bin(env: Path) -> Path:
    return env / ("Scripts" if os.name == "nt" else "bin")


def _exe(env: Path, name: str) -> str:
    suffix = ".exe" if os.name == "nt" and not name.endswith(".exe") else ""
    return str(_bin(env) / f"{name}{suffix}")


def run(cmd: list[str], **kwargs) -> None:
    """Echo and execute one environment-setup command, failing immediately."""

    print(f"> {' '.join(cmd)}")
    subprocess.check_call(cmd, **kwargs)


def _python_supported(version_info=sys.version_info) -> bool:
    version = (int(version_info[0]), int(version_info[1]))
    return MIN_PYTHON <= version < MAX_PYTHON


def main() -> None:
    """Create the requested environment and install its dependency profile."""

    parser = argparse.ArgumentParser(description="Create venv and install dependencies")
    parser.add_argument("--env", default=".venv", help="Virtualenv directory (default: .venv)")
    parser.add_argument(
        "--use-freeze",
        action="store_true",
        help="Install from requirements.lock.txt instead of requirements.in",
    )
    parser.add_argument("--extras", default="", help="Optional extras to install, e.g. 'dev' or 'ui,dev'")
    parser.add_argument("--editable", action="store_true", help="Install the package in editable mode (-e .)")
    args = parser.parse_args()

    if not _python_supported():
        sys.exit(
            f"ERROR: Python {SUPPORTED_PYTHON} is required. "
            "Use Python 3.11, 3.12, or 3.13 before continuing."
        )

    env = HERE / args.env
    if not env.exists():
        print(f"Creating virtual environment at {env} ...")
        run([sys.executable, "-m", "venv", str(env)])
    else:
        print(f"Using existing virtual environment at {env}")

    python = _exe(env, "python")

    run([python, "-m", "pip", "install", "-U", "pip", "wheel", "setuptools"])

    req_file = HERE / ("requirements.lock.txt" if args.use_freeze else "requirements.in")
    if not req_file.exists():
        sys.exit(f"Missing {req_file.name} next to this script.")

    run([python, "-m", "pip", "install", "-U", "-r", str(req_file)])

    extras_suffix = f"[{args.extras}]" if args.extras else ""
    pkg_spec = f".{extras_suffix}"
    # Do not pass -U here: when --use-freeze is selected, the already installed
    # snapshot must remain the resolver's preferred environment.
    install_cmd = [python, "-m", "pip", "install"]
    if args.editable:
        install_cmd.extend(["-e", pkg_spec])
    else:
        install_cmd.append(pkg_spec)
    run(install_cmd)

    act = _bin(env) / ("Activate.ps1" if os.name == "nt" else "activate")
    print("\nEnvironment ready.")
    if os.name == "nt":
        print(f"Activate: {env}\\Scripts\\Activate.ps1")
    else:
        print(f"Activate: source {act}")


if __name__ == "__main__":
    main()
