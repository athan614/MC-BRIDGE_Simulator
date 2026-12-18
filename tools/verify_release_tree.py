#!/usr/bin/env python3
"""Verify that an MC-BRIDGE release tree is clean and internally coherent."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote
import zipfile


REQUIRED_IMAGE_PATHS = (
    "docs/images/dashboard-run-review-dark.png",
    "docs/images/dashboard-run-scope-dark.png",
    "docs/images/dashboard-resume-current-dark.png",
    "docs/images/dashboard-resume-detected-dark.png",
    "docs/images/dashboard-system-map-dark.png",
    "docs/images/mc-bridge-architecture.png",
)

REQUIRED_PATHS = (
    ".github/workflows/ci.yml",
    "CITATION.cff",
    "CHANGELOG.md",
    "LICENSE",
    "README.md",
    "SECURITY.md",
    "docs/USER_MANUAL.md",
    *REQUIRED_IMAGE_PATHS,
    "docs/MC-BRIDGE_User_Manual_v1.1.docx",
    "docs/MC-BRIDGE_User_Manual_v1.1.pdf",
    "docs/VERSIONING.md",
    "mc_bridge/_version.py",
    "src/pipeline.py",
    "analysis/run_core_stages.py",
    "analysis/run_pipeline.py",
    "analysis/dashboard/app.py",
    "analysis/services/lod_qualification.py",
    "analysis/services/uncertainty.py",
    "analysis/tests/test_config_validation.py",
    "analysis/tests/test_heldout_lod.py",
    "analysis/tests/test_lod_qualification_services.py",
    "analysis/tests/test_uncertainty_services.py",
    "config/default.yaml",
    "pyproject.toml",
    "requirements.lock.txt",
    "src/mc_channel/transport.py",
    "src/mc_receiver/noise.py",
    "tests/test_continuous_noise.py",
    "tests/test_transport_square_area_observer.py",
    "RELEASE_MANIFEST.json",
)

FORBIDDEN_PARTS = {
    ".agents",
    ".codex",
    ".git",
    ".mypy_cache",
    ".playwright-mcp",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "experimental",
    "hatch_pet_rebuilds",
    "LEGACY",
    "paper_artifacts",
    "paper2_results_final",
    "results",
    "simulator_paper",
    "tmp",
    "utils",
    "venv",
}

FORBIDDEN_FILES = {
    "Paper2-OECT.py",
    "RELEASE_CHECKLIST.md",
    ".github/copilot-instructions.md",
    "analysis/run_simulator_paper.py",
    "analysis/dashboard/simulator_paper.py",
    "analysis/plots/fig_onsi_vs_rho_cc.py",
    "analysis/plots/generate_comparative_plots.py",
    "analysis/plots/generate_supplementary_figures.py",
    "analysis/plots/plot_input_output_gain.py",
    "analysis/run_noise_only.py",
    "analysis/stages/stage05_main_figures.py",
    "analysis/stages/stage06_supplementary.py",
    "analysis/stages/stage07_tables.py",
    "analysis/studies/isi_analytic_model.py",
    "analysis/studies/lod_ceiling_scan.py",
    "analysis/studies/run_noise_only.py",
    "analysis/tables/__init__.py",
    "analysis/tables/param_table.py",
    "analysis/tables/table_maker.py",
    "analysis/tests/test_calibrated_case_studies_revision.py",
    "analysis/tests/test_dashboard_simulator_paper.py",
    "analysis/tests/test_generate_supplementary_figures_cache.py",
    "analysis/tests/test_hierarchical_heldout_sensitivity.py",
    "analysis/tests/test_paper_metadata.py",
    "analysis/tests/test_paper_artifact_archive_consistency.py",
    "analysis/tests/test_pipeline_calibration.py",
    "analysis/tests/test_param_table.py",
    "analysis/tests/test_revision_calibration_transfer.py",
    "analysis/tests/test_simulator_paper_statistics.py",
    "analysis/tests/test_simulator_paper.py",
    "analysis/tests/test_sp21_binding_precision.py",
    "analysis/tests/test_stochastic_realism_revision.py",
    "analysis/tests/test_validation_detector_isi_revision.py",
    "config/simulator_paper_final.yaml",
    "config/reference_tri_channel.yaml",
    "requirements.latest.txt",
    "docs/images/dashboard-overview.jpg",
    "docs/images/dashboard-overview-dark.png",
    "docs/images/dashboard-run-setup.jpg",
    "docs/images/dashboard-results.jpg",
    "docs/images/dashboard-system-map.jpg",
    "docs/images/dashboard-active-run-dark.png",
    "docs/images/dashboard-results-dark.png",
    "src/analysis_utils.py",
    "tests/self_test_hybrid_amp.py",
    "tests/self_test_noise_scaling.py",
    "tests/test_propagation_count_sensitivity.py",
    "tests/test_revision_geometry.py",
    "tests/test_revision_noise_evidence.py",
    "tests/test_transport_applicability.py",
    "tools/build_paper_artifact_archive.py",
    "tools/build_user_manual.py",
    "tools/paper_artifact_reproduce.py",
    "tools/tests/test_paper_artifact_holdout_consistency.py",
}

PUBLIC_TEXT_FILES = {
    "README.md",
    "README_SETUP.md",
    "CITATION.cff",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "pyproject.toml",
    "Launch_MC-BRIDGE.bat",
    "Setup_MC-BRIDGE.bat",
    "docs/USER_MANUAL.md",
    "docs/CLI_REFERENCE.md",
    "docs/VERSIONING.md",
}

STALE_PUBLIC_PATTERNS = (
    re.compile(r"MCvD[_ -]?Simulator", re.IGNORECASE),
    re.compile(r"MCvD Control Panel", re.IGNORECASE),
    re.compile(r"mcvd-(?:simulate|master|core|pipeline|dashboard|simulator-paper)"),
    re.compile(r"Launch_MCvD|Setup_MCvD"),
)

OBSOLETE_NUMBERED_STAGE_PATTERN = re.compile(r"\bstage\s+[5-7]\b", re.IGNORECASE)

LOCAL_PATH_PATTERN = re.compile(
    r"(?:[A-Za-z]:(?:\\Users\\|/\x55sers/)|" + "/" + r"Users/|" + "/" + r"home/)[^\s`\"']+"
)
LOCAL_PATH_BYTE_MARKERS = (b":\\users\\", b":/users/", b"/users/", b"/home/")
MARKDOWN_LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
VERSION_PATTERN = re.compile(r'^__version__\s*=\s*["\']([^"\']+)["\']\s*$', re.MULTILINE)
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
# The builder writes these text files with LF endings (CRLF for Windows
# scripts); source parity is compared in the same canonical form.
TEXT_FILE_NAMES = {".gitattributes", ".gitignore", "LICENSE", "Makefile"}
CRLF_SUFFIXES = {".bat", ".ps1"}
HIGH_CONFIDENCE_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b"),
)
LOCK_REQUIREMENT_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+==[^\s=<>!~]+$")
REQUIRED_LOCK_PACKAGES = {
    "altair",
    "matplotlib",
    "numpy",
    "pandas",
    "pyarrow",
    "pyyaml",
    "scipy",
    "streamlit",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(path: Path) -> str:
    """Hash a text file with canonical line endings and any other file as it is."""
    suffix = path.suffix.lower()
    if suffix not in TEXT_SUFFIXES and path.name not in TEXT_FILE_NAMES:
        return _sha256(path)
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if suffix in CRLF_SUFFIXES:
        data = data.replace(b"\n", b"\r\n")
    return hashlib.sha256(data).hexdigest()


def _verify_markdown_links(root: Path, path: Path, errors: list[str]) -> None:
    text = path.read_text(encoding="utf-8")
    for raw_target in MARKDOWN_LINK_PATTERN.findall(text):
        target = raw_target.strip().split(maxsplit=1)[0].strip("<>")
        if not target or target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        target = unquote(target.split("#", 1)[0])
        resolved = (path.parent / target).resolve(strict=False)
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            errors.append(f"Markdown link escapes release tree: {path.relative_to(root)} -> {target}")
            continue
        if not resolved.exists():
            errors.append(f"Broken local Markdown link: {path.relative_to(root)} -> {target}")


def _read_release_version(root: Path, errors: list[str]) -> str | None:
    version_file = root / "mc_bridge" / "_version.py"
    if not version_file.is_file():
        return None
    match = VERSION_PATTERN.search(version_file.read_text(encoding="utf-8"))
    if not match:
        errors.append("Could not parse runtime version from mc_bridge/_version.py")
        return None
    return match.group(1)


def _scan_text_file(root: Path, path: Path, errors: list[str]) -> None:
    relative = path.relative_to(root).as_posix()
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeError as exc:
        errors.append(f"UTF-8 decoding failed for {relative}: {exc}")
        return
    if match := LOCAL_PATH_PATTERN.search(text):
        errors.append(f"Absolute local path in {relative}: {match.group(0)!r}")
    for pattern in HIGH_CONFIDENCE_SECRET_PATTERNS:
        if match := pattern.search(text):
            errors.append(f"Potential embedded credential in {relative}: {match.group(0)[:18]!r}...")
    if relative.startswith(("analysis/", "config/", "examples/", "mc_bridge/", "src/", "tests/")):
        if re.search(r"simulator[_ -]?paper|run_simulator_paper", text, re.IGNORECASE):
            errors.append(f"Temporary simulator-paper identifier in release source: {relative}")
        if match := OBSOLETE_NUMBERED_STAGE_PATTERN.search(text):
            errors.append(
                f"Obsolete numbered-stage label in release source: {relative}: {match.group(0)!r}"
            )


def _verify_docx(root: Path, relative: str, errors: list[str]) -> None:
    path = root / relative
    if not path.is_file():
        return
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            for required in ("[Content_Types].xml", "word/document.xml", "word/styles.xml"):
                if required not in names:
                    errors.append(f"Invalid DOCX package {relative}: missing {required}")
            if corrupt := archive.testzip():
                errors.append(f"Corrupt DOCX package {relative}: {corrupt}")
            for member in sorted(names):
                if not member.endswith((".xml", ".rels")):
                    continue
                text = archive.read(member).decode("utf-8", errors="ignore")
                if match := LOCAL_PATH_PATTERN.search(text):
                    errors.append(
                        f"Absolute local path in {relative}:{member}: {match.group(0)!r}"
                    )
    except (OSError, zipfile.BadZipFile) as exc:
        errors.append(f"Unreadable DOCX package {relative}: {exc}")


def _verify_pdf(root: Path, relative: str, errors: list[str]) -> None:
    path = root / relative
    if not path.is_file():
        return
    try:
        data = path.read_bytes()
        with path.open("rb") as handle:
            if data[:5] != b"%PDF-":
                errors.append(f"Invalid PDF header: {relative}")
                return
            handle.seek(max(path.stat().st_size - 1024, 0))
            if b"%%EOF" not in handle.read():
                errors.append(f"Invalid PDF trailer: {relative}")
        lowered = data.lower()
        if any(marker in lowered for marker in LOCAL_PATH_BYTE_MARKERS):
            errors.append(f"Possible absolute local path in PDF metadata: {relative}")
    except OSError as exc:
        errors.append(f"Unreadable PDF {relative}: {exc}")


def _verify_jpeg(root: Path, relative: str, errors: list[str]) -> None:
    path = root / relative
    if not path.is_file():
        return
    try:
        data = path.read_bytes()
        if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
            errors.append(f"Invalid JPEG structure: {relative}")
            return
        lowered = data.lower()
        if any(marker in lowered for marker in LOCAL_PATH_BYTE_MARKERS):
            errors.append(f"Possible absolute local path in JPEG metadata: {relative}")
    except OSError as exc:
        errors.append(f"Unreadable JPEG {relative}: {exc}")


def _verify_png(root: Path, relative: str, errors: list[str]) -> None:
    path = root / relative
    if not path.is_file():
        return
    try:
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or b"IEND" not in data[-32:]:
            errors.append(f"Invalid PNG structure: {relative}")
            return
        lowered = data.lower()
        if any(marker in lowered for marker in LOCAL_PATH_BYTE_MARKERS):
            errors.append(f"Possible absolute local path in PNG metadata: {relative}")
    except OSError as exc:
        errors.append(f"Unreadable PNG {relative}: {exc}")


def _verify_lockfile(root: Path, errors: list[str]) -> None:
    path = root / "requirements.lock.txt"
    if not path.is_file():
        return

    package_names: set[str] = set()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not LOCK_REQUIREMENT_PATTERN.fullmatch(line):
            errors.append(
                "requirements.lock.txt must contain exact package pins only: "
                f"line {line_number}: {line!r}"
            )
            continue
        package_names.add(line.split("==", 1)[0].lower().replace("_", "-"))

    missing = sorted(REQUIRED_LOCK_PACKAGES - package_names)
    if missing:
        errors.append(
            "requirements.lock.txt is missing required runtime/UI pins: "
            + ", ".join(missing)
        )


def _verify_source_parity(
    release_root: Path,
    source_root: Path,
    errors: list[str],
) -> None:
    """Ensure a separately built release tree matches its current source files."""
    release_root = release_root.resolve()
    source_root = source_root.resolve()
    if release_root == source_root:
        return

    for released_path in sorted(release_root.rglob("*")):
        if not released_path.is_file():
            continue
        relative = released_path.relative_to(release_root)
        if relative == Path("RELEASE_MANIFEST.json"):
            continue

        source_path = source_root / relative
        if not source_path.is_file():
            errors.append(
                "Released file has no current source counterpart: "
                f"{relative.as_posix()}"
            )
        elif _canonical_sha256(source_path) != _canonical_sha256(released_path):
            errors.append(
                "Released file is stale relative to source: "
                f"{relative.as_posix()}"
            )


def main(argv: list[str] | None = None) -> int:
    """Validate a release tree and return a process-compatible status code."""
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[0] if args else "PRODUCTION").resolve()
    errors: list[str] = []

    if not root.is_dir():
        print(f"Release tree does not exist: {root}", file=sys.stderr)
        return 2

    for relative in REQUIRED_PATHS:
        if not (root / relative).is_file():
            errors.append(f"Missing required path: {relative}")

    _verify_docx(root, "docs/MC-BRIDGE_User_Manual_v1.1.docx", errors)
    _verify_pdf(root, "docs/MC-BRIDGE_User_Manual_v1.1.pdf", errors)
    for relative in REQUIRED_IMAGE_PATHS:
        _verify_png(root, relative, errors)

    images_root = root / "docs" / "images"
    if images_root.is_dir():
        actual_images = {
            path.relative_to(root).as_posix()
            for path in images_root.rglob("*")
            if path.is_file()
        }
        for relative in sorted(actual_images - set(REQUIRED_IMAGE_PATHS)):
            errors.append(f"Unexpected documentation image in release: {relative}")
    _verify_lockfile(root, errors)

    entries = sorted(root.rglob("*"))
    for path in entries:
        relative = path.relative_to(root)
        if any(part in FORBIDDEN_PARTS for part in relative.parts):
            errors.append(f"Forbidden path in release: {relative.as_posix()}")

    files = [path for path in entries if path.is_file()]
    for path in files:
        relative = path.relative_to(root)
        relative_posix = relative.as_posix()
        if relative_posix in FORBIDDEN_FILES or path.suffix.lower() in {".pyc", ".pyo"}:
            errors.append(f"Forbidden file in release: {relative_posix}")
        if path.stat().st_size > 25 * 1024 * 1024:
            errors.append(f"Unexpected file larger than 25 MiB: {relative_posix}")

        if path.suffix == ".py":
            try:
                compile(path.read_text(encoding="utf-8"), str(path), "exec")
            except (SyntaxError, UnicodeError) as exc:
                errors.append(f"Python syntax/encoding error in {relative_posix}: {exc}")

        if path.suffix.lower() == ".md":
            _verify_markdown_links(root, path, errors)
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {"Makefile", ".gitignore"}:
            _scan_text_file(root, path, errors)

    _verify_source_parity(root, Path(__file__).resolve().parents[1], errors)

    for relative in PUBLIC_TEXT_FILES:
        path = root / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in STALE_PUBLIC_PATTERNS:
            if match := pattern.search(text):
                errors.append(f"Stale public branding in {relative}: {match.group(0)!r}")
    release_version = _read_release_version(root, errors)
    citation_text = (root / "CITATION.cff").read_text(encoding="utf-8") if (root / "CITATION.cff").exists() else ""
    if release_version and f'version: "{release_version}"' not in citation_text:
        errors.append(f"CITATION.cff version does not match runtime version {release_version}")
    pyproject_text = (root / "pyproject.toml").read_text(encoding="utf-8") if (root / "pyproject.toml").exists() else ""
    if 'dynamic = ["version"]' not in pyproject_text:
        errors.append("pyproject.toml must source the version dynamically")

    manifest_path = root / "RELEASE_MANIFEST.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            records = manifest.get("files", [])
            if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
                raise TypeError("manifest files must be a list of objects")
            if release_version and manifest.get("version") != release_version:
                errors.append(f"Release manifest version does not match runtime version {release_version}")
            if manifest.get("schema") != "mc_bridge_release_manifest.v1":
                errors.append("Unexpected release manifest schema")
            record_paths = [str(record.get("path", "")) for record in records]
            if len(record_paths) != len(set(record_paths)):
                errors.append("Release manifest contains duplicate paths")
            actual_paths = {
                path.relative_to(root).as_posix()
                for path in files
                if path.name != "RELEASE_MANIFEST.json"
            }
            if set(record_paths) != actual_paths:
                missing_records = sorted(actual_paths - set(record_paths))
                extra_records = sorted(set(record_paths) - actual_paths)
                if missing_records:
                    errors.append(f"Files missing from manifest: {', '.join(missing_records[:8])}")
                if extra_records:
                    errors.append(f"Manifest lists absent files: {', '.join(extra_records[:8])}")
            if manifest.get("file_count") != len(records):
                errors.append("Release manifest file_count does not match its records")
            expected_bytes = sum(int(record.get("size_bytes", -1)) for record in records)
            if manifest.get("total_bytes") != expected_bytes:
                errors.append("Release manifest total_bytes does not match its records")
            for record in records:
                relative = Path(str(record["path"]))
                if relative.is_absolute() or ".." in relative.parts:
                    errors.append(f"Unsafe manifest path: {record['path']}")
                    continue
                path = root / relative
                if not path.is_file():
                    errors.append(f"Manifest file missing: {record['path']}")
                    continue
                if path.stat().st_size != int(record["size_bytes"]):
                    errors.append(f"Manifest size mismatch: {record['path']}")
                if _sha256(path) != str(record["sha256"]):
                    errors.append(f"Manifest hash mismatch: {record['path']}")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid release manifest: {exc}")

    if errors:
        print("MC-BRIDGE release verification FAILED", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    total_bytes = sum(path.stat().st_size for path in files)
    print(f"MC-BRIDGE release verification passed: {len(files)} files, {total_bytes} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
