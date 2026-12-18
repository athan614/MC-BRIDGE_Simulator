#!/usr/bin/env python3
"""Build the clean MC-BRIDGE GitHub release tree under ``PRODUCTION``."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = (ROOT / "PRODUCTION").resolve()

ROOT_FILES = (
    ".gitattributes",
    ".gitignore",
    "CITATION.cff",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "environment.yml",
    "Launch_MC-BRIDGE.bat",
    "LICENSE",
    "pyproject.toml",
    "README.md",
    "requirements.in",
    "requirements.lock.txt",
    "SECURITY.md",
    "setup_env.py",
    "setup_project.py",
    "Setup_MC-BRIDGE.bat",
)

SOURCE_DIRS = (
    ".github",
    "analysis",
    "config",
    "examples",
    "mc_bridge",
    "src",
    "tests",
    "tools",
)

DOC_FILES = (
    "CLI_REFERENCE.md",
    "MC-BRIDGE_User_Manual_v1.1.docx",
    "MC-BRIDGE_User_Manual_v1.1.pdf",
    "USER_MANUAL.md",
    "VERSIONING.md",
)

DOC_IMAGE_FILES = (
    "dashboard-run-review-dark.png",
    "dashboard-run-scope-dark.png",
    "dashboard-resume-current-dark.png",
    "dashboard-resume-detected-dark.png",
    "dashboard-system-map-dark.png",
    "mc-bridge-architecture.png",
)

EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "experimental",
    "paper_artifacts",
    "simulator_paper",
}

EXCLUDED_RELATIVE_FILES = {
    Path(".github/copilot-instructions.md"),
    Path("analysis/dashboard/simulator_paper.py"),
    Path("analysis/plots/fig_onsi_vs_rho_cc.py"),
    Path("analysis/plots/generate_comparative_plots.py"),
    Path("analysis/plots/generate_supplementary_figures.py"),
    Path("analysis/plots/plot_input_output_gain.py"),
    Path("analysis/run_noise_only.py"),
    Path("analysis/run_simulator_paper.py"),
    Path("analysis/stages/stage05_main_figures.py"),
    Path("analysis/stages/stage06_supplementary.py"),
    Path("analysis/stages/stage07_tables.py"),
    Path("analysis/studies/isi_analytic_model.py"),
    Path("analysis/studies/lod_ceiling_scan.py"),
    Path("analysis/studies/run_noise_only.py"),
    Path("analysis/tables/__init__.py"),
    Path("analysis/tables/param_table.py"),
    Path("analysis/tables/table_maker.py"),
    Path("analysis/tests/test_calibrated_case_studies_revision.py"),
    Path("analysis/tests/test_dashboard_simulator_paper.py"),
    Path("analysis/tests/test_generate_supplementary_figures_cache.py"),
    Path("analysis/tests/test_hierarchical_heldout_sensitivity.py"),
    Path("analysis/tests/test_paper_metadata.py"),
    Path("analysis/tests/test_pipeline_calibration.py"),
    Path("analysis/tests/test_param_table.py"),
    Path("analysis/tests/test_paper_artifact_archive_consistency.py"),
    Path("analysis/tests/test_revision_calibration_transfer.py"),
    Path("analysis/tests/test_simulator_paper_statistics.py"),
    Path("analysis/tests/test_simulator_paper.py"),
    Path("analysis/tests/test_sp21_binding_precision.py"),
    Path("analysis/tests/test_stochastic_realism_revision.py"),
    Path("analysis/tests/test_validation_detector_isi_revision.py"),
    Path("config/reference_tri_channel.yaml"),
    Path("config/simulator_paper_final.yaml"),
    Path("src/analysis_utils.py"),
    Path("tests/self_test_hybrid_amp.py"),
    Path("tests/self_test_noise_scaling.py"),
    Path("tests/test_propagation_count_sensitivity.py"),
    Path("tests/test_revision_geometry.py"),
    Path("tests/test_revision_noise_evidence.py"),
    Path("tests/test_transport_applicability.py"),
    Path("tools/build_paper_artifact_archive.py"),
    Path("tools/paper_artifact_reproduce.py"),
    Path("tools/build_user_manual.py"),
    Path("tools/tests/test_paper_artifact_holdout_consistency.py"),
}

EXCLUDED_SUFFIXES = {".pyc", ".pyo"}

# Text files are written with canonical line endings (LF; CRLF for Windows
# scripts) before they are hashed, so the manifest does not depend on the
# line-ending settings of the checkout the tree is built from. The suffixes
# match the text suffixes of tools/verify_release_tree.py.
TEXT_SUFFIXES = {
    ".bat",
    ".cff",
    ".csv",
    ".in",
    ".json",
    ".m",
    ".md",
    ".mjs",
    ".ps1",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
TEXT_FILE_NAMES = {".gitattributes", ".gitignore", "LICENSE", "Makefile"}
CRLF_SUFFIXES = {".bat", ".ps1"}

REQUIRED_PUBLIC_BASE_PATHS = {
    Path("analysis/services/lod_qualification.py"),
    Path("analysis/services/uncertainty.py"),
    Path("analysis/tests/test_config_validation.py"),
    Path("analysis/tests/test_heldout_lod.py"),
    Path("analysis/tests/test_lod_qualification_services.py"),
    Path("analysis/tests/test_uncertainty_services.py"),
    Path("src/mc_channel/transport.py"),
    Path("src/mc_receiver/noise.py"),
    Path("tests/test_continuous_noise.py"),
    Path("tests/test_transport_square_area_observer.py"),
}

VERSION_PATTERN = re.compile(r'^__version__\s*=\s*["\']([^"\']+)["\']\s*$', re.MULTILINE)


def _allowed(relative: Path) -> bool:
    if relative in EXCLUDED_RELATIVE_FILES:
        return False
    if any(part in EXCLUDED_DIR_NAMES for part in relative.parts):
        return False
    if relative.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if any(part.endswith(".egg-info") for part in relative.parts):
        return False
    return True


def _is_text_file(name: str) -> bool:
    return Path(name).suffix.lower() in TEXT_SUFFIXES or name in TEXT_FILE_NAMES


def _canonical_text_bytes(name: str, data: bytes) -> bytes:
    """Return text with LF line endings, or CRLF for ``.bat`` and ``.ps1`` files."""

    data = data.replace(b"\r\n", b"\n")
    if Path(name).suffix.lower() in CRLF_SUFFIXES:
        data = data.replace(b"\n", b"\r\n")
    return data


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not _is_text_file(destination.name):
        shutil.copy2(source, destination)
        return
    destination.write_bytes(_canonical_text_bytes(destination.name, source.read_bytes()))
    shutil.copystat(source, destination)


def _clear_readonly_and_retry(function, path: str, _exc_info) -> None:
    """Permit replacement of copied read-only files on Windows."""

    os.chmod(path, stat.S_IWRITE)
    function(path)


def _prepare_output_dir(output: Path = OUTPUT) -> None:
    """Clear the release tree, tolerating only empty Windows-locked folders.

    A terminal, editor, or Explorer extension can hold a directory handle after
    every file beneath it has been removed. Reusing that empty directory is
    safe because the builder repopulates an explicit allowlist and the release
    verifier rejects unexpected files. Any surviving file remains fatal.
    """

    if not output.exists():
        output.mkdir(parents=True)
        return

    try:
        shutil.rmtree(output, onerror=_clear_readonly_and_retry)
    except PermissionError as error:
        if getattr(error, "winerror", None) != 32:
            raise
        # ``rmtree`` stops at the first locked directory, so explicitly clear
        # every remaining file before deciding whether the skeleton is safe to
        # reuse. A locked file still fails loudly.
        for path in sorted(output.rglob("*"), key=lambda item: len(item.parts), reverse=True):
            if not (path.is_file() or path.is_symlink()):
                continue
            try:
                path.unlink()
            except PermissionError:
                os.chmod(path, stat.S_IWRITE)
                path.unlink()
        surviving_files = [
            path
            for path in output.rglob("*")
            if path.is_file() or path.is_symlink()
        ]
        if surviving_files:
            names = ", ".join(str(path.relative_to(output)) for path in surviving_files[:5])
            raise RuntimeError(
                "Refusing to reuse a partially cleared production tree. "
                f"Surviving files: {names}"
            ) from error
        for directory in sorted(
            (path for path in output.rglob("*") if path.is_dir()),
            key=lambda path: len(path.parts),
            reverse=True,
        ):
            try:
                directory.rmdir()
            except OSError as directory_error:
                # WinError 32 is the empty folder with an open handle, 145 is
                # an ancestor that still contains such a folder, and 5 can be
                # an inherited read-only directory attribute. Files were
                # already proved absent, so retaining this skeleton is safe.
                if getattr(directory_error, "winerror", None) not in {5, 32, 145}:
                    raise
    output.mkdir(parents=True, exist_ok=True)


def _copy_tree(source_root: Path, relative_root: Path) -> None:
    for source in sorted(source_root.rglob("*")):
        if not source.is_file():
            continue
        relative = relative_root / source.relative_to(source_root)
        if _allowed(relative):
            _copy_file(source, OUTPUT / relative)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_version() -> str:
    version_file = ROOT / "mc_bridge" / "_version.py"
    match = VERSION_PATTERN.search(version_file.read_text(encoding="utf-8"))
    if not match:
        raise RuntimeError(f"Could not read release version from {version_file}")
    return match.group(1)


def _write_manifest(output: Path = OUTPUT) -> None:
    # Native Path ordering is case-sensitive on POSIX and case-insensitive on Windows.
    def path_key(path: Path) -> tuple[str, str]:
        name = path.relative_to(output).as_posix()
        return name.casefold(), name

    files = [
        path
        for path in sorted(output.rglob("*"), key=path_key)
        if path.is_file() and path.name != "RELEASE_MANIFEST.json"
    ]
    records = [
        {
            "path": path.relative_to(output).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    payload = {
        "schema": "mc_bridge_release_manifest.v1",
        "version": _release_version(),
        "file_count": len(records),
        "total_bytes": sum(record["size_bytes"] for record in records),
        "files": records,
    }
    (output / "RELEASE_MANIFEST.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _validate_public_release_scope() -> None:
    """Fail closed if required base-release files were not copied."""

    missing = sorted(
        relative.as_posix()
        for relative in REQUIRED_PUBLIC_BASE_PATHS
        if not (OUTPUT / relative).is_file()
    )
    if missing:
        raise RuntimeError(
            "Production tree is missing required public files: " + ", ".join(missing)
        )

    leaked = sorted(
        relative.as_posix()
        for relative in EXCLUDED_RELATIVE_FILES
        if (OUTPUT / relative).exists()
    )
    if leaked:
        raise RuntimeError(
            "Production tree contains development-only files: " + ", ".join(leaked)
        )


def main() -> int:
    """Recreate the curated production tree and write its integrity manifest."""
    expected = (ROOT / "PRODUCTION").resolve()
    if OUTPUT != expected or OUTPUT == ROOT.resolve():
        raise RuntimeError(f"Refusing unsafe production output path: {OUTPUT}")

    _prepare_output_dir()

    missing = [name for name in ROOT_FILES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required release files: {', '.join(missing)}")
    missing_dirs = [name for name in SOURCE_DIRS if not (ROOT / name).is_dir()]
    if missing_dirs:
        raise FileNotFoundError(f"Missing required release directories: {', '.join(missing_dirs)}")

    for name in ROOT_FILES:
        _copy_file(ROOT / name, OUTPUT / name)

    for name in SOURCE_DIRS:
        source = ROOT / name
        _copy_tree(source, Path(name))

    docs_output = OUTPUT / "docs"
    docs_output.mkdir(parents=True, exist_ok=True)
    for name in DOC_FILES:
        source = ROOT / "docs" / name
        if not source.is_file():
            raise FileNotFoundError(f"Missing required documentation artifact: {source}")
        _copy_file(source, docs_output / name)
    images_output = docs_output / "images"
    images_output.mkdir(parents=True, exist_ok=True)
    for name in DOC_IMAGE_FILES:
        source = ROOT / "docs" / "images" / name
        if not source.is_file():
            raise FileNotFoundError(f"Missing required documentation image: {source}")
        _copy_file(source, images_output / name)

    _validate_public_release_scope()
    _write_manifest()
    print(f"Built MC-BRIDGE v{_release_version()} production tree: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
