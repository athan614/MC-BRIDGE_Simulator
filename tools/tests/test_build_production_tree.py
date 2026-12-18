"""Release-scope policy tests for the curated production-tree builder."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from tools import build_production_tree as builder
from tools import verify_release_tree as verifier


def test_required_public_base_files_are_allowed() -> None:
    expected = {
        Path("analysis/services/lod_qualification.py"),
        Path("analysis/services/uncertainty.py"),
        Path("analysis/tests/test_config_validation.py"),
        Path("analysis/tests/test_uncertainty_services.py"),
        Path("src/mc_channel/transport.py"),
        Path("src/mc_receiver/noise.py"),
        Path("tests/test_continuous_noise.py"),
        Path("tests/test_transport_square_area_observer.py"),
    }

    assert expected <= builder.REQUIRED_PUBLIC_BASE_PATHS
    assert all(builder._allowed(relative) for relative in expected)


def test_development_and_publication_only_sources_are_excluded() -> None:
    expected = {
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
        Path("analysis/tests/test_hierarchical_heldout_sensitivity.py"),
        Path("analysis/tests/test_generate_supplementary_figures_cache.py"),
        Path("analysis/tests/test_paper_metadata.py"),
        Path("analysis/tests/test_paper_artifact_archive_consistency.py"),
        Path("analysis/tests/test_pipeline_calibration.py"),
        Path("analysis/tests/test_param_table.py"),
        Path("analysis/tests/test_revision_calibration_transfer.py"),
        Path("analysis/tests/test_simulator_paper_statistics.py"),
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
        Path("tools/tests/test_paper_artifact_holdout_consistency.py"),
    }

    assert expected <= builder.EXCLUDED_RELATIVE_FILES
    assert all(not builder._allowed(relative) for relative in expected)
    assert not builder._allowed(Path("analysis/simulator_paper/runner.py"))


def test_release_uses_one_canonical_resolved_lockfile() -> None:
    assert "requirements.lock.txt" in builder.ROOT_FILES
    assert "requirements.latest.txt" not in builder.ROOT_FILES
    assert "RELEASE_CHECKLIST.md" not in builder.ROOT_FILES
    assert "RELEASE_CHECKLIST.md" in verifier.FORBIDDEN_FILES


def test_release_documentation_images_use_an_exact_allowlist() -> None:
    expected_names = {
        "dashboard-run-review-dark.png",
        "dashboard-run-scope-dark.png",
        "dashboard-resume-current-dark.png",
        "dashboard-resume-detected-dark.png",
        "dashboard-system-map-dark.png",
        "mc-bridge-architecture.png",
    }

    assert set(builder.DOC_IMAGE_FILES) == expected_names
    assert set(verifier.REQUIRED_IMAGE_PATHS) == {
        f"docs/images/{name}" for name in expected_names
    }
    manual = (builder.ROOT / "docs" / "USER_MANUAL.md").read_text(encoding="utf-8")
    manual_image_names = {
        Path(match).name
        for match in re.findall(r"!\[[^\]]*\]\((images/[^)\s]+)", manual)
    }
    source_image_names = {
        path.name for path in (builder.ROOT / "docs" / "images").iterdir() if path.is_file()
    }
    assert manual_image_names == expected_names
    assert source_image_names == expected_names


def test_prepare_output_dir_reuses_only_an_empty_locked_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "PRODUCTION"
    (output / "docs").mkdir(parents=True)
    (output / "stale.txt").write_text("stale", encoding="utf-8")
    locked = PermissionError(13, "directory in use", str(output / "docs"))
    locked.winerror = 32

    def raise_locked(*_args, **_kwargs) -> None:
        raise locked

    monkeypatch.setattr(builder.shutil, "rmtree", raise_locked)
    builder._prepare_output_dir(output)

    assert output.is_dir()
    assert list(output.iterdir()) == []


def test_source_documentation_images_pass_release_validation() -> None:
    errors: list[str] = []

    for relative in verifier.REQUIRED_IMAGE_PATHS:
        assert (builder.ROOT / relative).is_file()
        verifier._verify_png(builder.ROOT, relative, errors)

    assert errors == []


def test_release_excludes_sp_workflows_results_and_optional_matlab_tools() -> None:
    assert "paper_artifacts" not in builder.SOURCE_DIRS
    assert "utils" not in builder.SOURCE_DIRS
    assert "paper_artifacts" in builder.EXCLUDED_DIR_NAMES
    assert "simulator_paper" in builder.EXCLUDED_DIR_NAMES
    assert "paper_artifacts" in verifier.FORBIDDEN_PARTS
    assert "results" in verifier.FORBIDDEN_PARTS
    assert "utils" in verifier.FORBIDDEN_PARTS
    assert ".github/copilot-instructions.md" in verifier.FORBIDDEN_FILES
    assert "analysis/run_simulator_paper.py" in verifier.FORBIDDEN_FILES
    assert "tools/paper_artifact_reproduce.py" in verifier.FORBIDDEN_FILES
    assert (
        "tools/tests/test_paper_artifact_holdout_consistency.py"
        in verifier.FORBIDDEN_FILES
    )
    assert not builder._allowed(Path("paper_artifacts/figures/fig02_convergence.png"))


def test_lockfile_verifier_requires_exact_public_runtime_pins(tmp_path: Path) -> None:
    valid = "\n".join(
        f"{name}==1.0" for name in sorted(verifier.REQUIRED_LOCK_PACKAGES)
    )
    (tmp_path / "requirements.lock.txt").write_text(valid + "\n", encoding="utf-8")
    errors: list[str] = []

    verifier._verify_lockfile(tmp_path, errors)

    assert errors == []


def test_lockfile_verifier_rejects_ranges_and_local_references(tmp_path: Path) -> None:
    lockfile = tmp_path / "requirements.lock.txt"
    lockfile.write_text("numpy>=2\nlocal @ file:///tmp/local\n", encoding="utf-8")
    errors: list[str] = []

    verifier._verify_lockfile(tmp_path, errors)

    assert any("exact package pins only" in error for error in errors)
    assert any("missing required runtime/UI pins" in error for error in errors)


def test_release_verifier_detects_stale_or_orphaned_source_files(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    release_root = tmp_path / "release"
    source_root.mkdir()
    release_root.mkdir()
    (source_root / "same.txt").write_text("current\n", encoding="utf-8")
    (release_root / "same.txt").write_text("current\n", encoding="utf-8")
    (release_root / "RELEASE_MANIFEST.json").write_text("{}\n", encoding="utf-8")
    errors: list[str] = []

    verifier._verify_source_parity(release_root, source_root, errors)

    assert errors == []

    (release_root / "same.txt").write_text("stale\n", encoding="utf-8")
    (release_root / "orphan.txt").write_text("orphan\n", encoding="utf-8")
    verifier._verify_source_parity(release_root, source_root, errors)

    assert "Released file is stale relative to source: same.txt" in errors
    assert "Released file has no current source counterpart: orphan.txt" in errors


def test_builder_and_verifier_classify_text_files_alike() -> None:
    assert builder.TEXT_SUFFIXES == verifier.TEXT_SUFFIXES
    assert builder.TEXT_FILE_NAMES == verifier.TEXT_FILE_NAMES
    assert builder.CRLF_SUFFIXES == verifier.CRLF_SUFFIXES == {".bat", ".ps1"}


def _gitattributes_text_suffixes(path: Path) -> set[str]:
    suffixes = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].startswith("*.") and "text" in fields[1:]:
            suffixes.add(fields[0][1:].lower())
    return suffixes


def test_every_suffix_that_gitattributes_declares_as_text_is_text_for_both_tools() -> None:
    gitattributes = Path(__file__).resolve().parents[2] / ".gitattributes"
    if not gitattributes.is_file():
        pytest.skip(".gitattributes is not present in this tree")
    declared = _gitattributes_text_suffixes(gitattributes)

    assert {".csv", ".m", ".py"} <= declared
    assert declared <= builder.TEXT_SUFFIXES
    assert declared <= verifier.TEXT_SUFFIXES


@pytest.mark.parametrize("name", ["table.csv", "model.m"])
def test_csv_and_m_files_are_written_and_hashed_with_lf_endings(tmp_path: Path, name: str) -> None:
    lf = tmp_path / "lf" / name
    crlf = tmp_path / "crlf" / name
    for path, newline in ((lf, b"\n"), (crlf, b"\r\n")):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"a,b\n1,2\n".replace(b"\n", newline))

    for source in (lf, crlf):
        destination = tmp_path / "release" / source.parent.name / name
        builder._copy_file(source, destination)
        assert destination.read_bytes() == b"a,b\n1,2\n"

    assert verifier._canonical_sha256(crlf) == verifier._canonical_sha256(lf)


def _write_release_sources(root: Path, newline: bytes) -> dict[str, Path]:
    texts = {
        "LICENSE": b"MIT License\nCopyright\n",
        "README.md": b"# Title\n\nText line.\n",
        "Setup_MC-BRIDGE.bat": b"@echo off\necho setup\n",
        "src/module.py": b'"""Doc."""\n\nVALUE = 1\n',
    }
    sources: dict[str, Path] = {}
    for relative, text in texts.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.replace(b"\n", newline))
        sources[relative] = path
    binary = root / "docs" / "images" / "figure.png"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"\x89PNG\r\n\x1a\n\r\nbinary\nIEND")
    sources["docs/images/figure.png"] = binary
    return sources


def test_manifest_orders_mixed_case_paths_consistently(tmp_path: Path) -> None:
    _write_release_sources(tmp_path, b"\n")
    builder._write_manifest(tmp_path)
    manifest = json.loads((tmp_path / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    assert [entry["path"] for entry in manifest["files"]] == [
        "docs/images/figure.png",
        "LICENSE",
        "README.md",
        "Setup_MC-BRIDGE.bat",
        "src/module.py",
    ]


def test_manifest_does_not_depend_on_checkout_line_endings(tmp_path: Path) -> None:
    manifests = []
    for label, newline in (("lf", b"\n"), ("crlf", b"\r\n")):
        sources = _write_release_sources(tmp_path / f"source_{label}", newline)
        output = tmp_path / f"release_{label}"
        for relative, source in sources.items():
            builder._copy_file(source, output / relative)
        builder._write_manifest(output)
        manifests.append((output / "RELEASE_MANIFEST.json").read_bytes())

        assert (output / "src/module.py").read_bytes() == b'"""Doc."""\n\nVALUE = 1\n'
        assert (output / "LICENSE").read_bytes() == b"MIT License\nCopyright\n"
        assert (output / "Setup_MC-BRIDGE.bat").read_bytes() == b"@echo off\r\necho setup\r\n"
        assert (output / "docs/images/figure.png").read_bytes() == sources[
            "docs/images/figure.png"
        ].read_bytes()

    assert manifests[0] == manifests[1]
    assert b"\r" not in manifests[0]


def test_release_verifier_compares_source_parity_in_canonical_line_endings(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    release_root = tmp_path / "release"
    _write_release_sources(source_root, b"\r\n")
    released = _write_release_sources(release_root, b"\n")
    bat = released["Setup_MC-BRIDGE.bat"]
    bat.write_bytes(bat.read_bytes().replace(b"\n", b"\r\n"))
    errors: list[str] = []

    verifier._verify_source_parity(release_root, source_root, errors)

    assert errors == []

    (source_root / "src/module.py").write_bytes(b'"""Doc."""\r\n\r\nVALUE = 2\r\n')
    verifier._verify_source_parity(release_root, source_root, errors)

    assert errors == ["Released file is stale relative to source: src/module.py"]


def test_release_metadata_names_the_runtime_version() -> None:
    version = builder._release_version()
    major_minor = ".".join(version.split(".")[:2])
    root = builder.ROOT

    def read(relative: str) -> str:
        return (root / relative).read_text(encoding="utf-8")

    assert f'version: "{version}"' in read("CITATION.cff")
    assert f"## [{version}]" in read("CHANGELOG.md")
    assert f"[{version}]: https://" in read("CHANGELOG.md")
    readme = read("README.md")
    assert f"badge/version-{version}-" in readme
    assert f"`MC-BRIDGE {version}`" in readme
    assert f"tag **v{version}**" in readme
    manual = read("docs/USER_MANUAL.md")
    assert f"**Version:** {version}  \n" in manual
    assert f"\nMC-BRIDGE {version}\n" in manual
    assert f"reports `MC-BRIDGE {version}`" in read("docs/CLI_REFERENCE.md")
    assert f"tag **v{version}**" in read("docs/VERSIONING.md")

    manual_names = {
        f"MC-BRIDGE_User_Manual_v{major_minor}.docx",
        f"MC-BRIDGE_User_Manual_v{major_minor}.pdf",
    }
    assert manual_names <= set(builder.DOC_FILES)
    assert {f"docs/{name}" for name in manual_names} <= set(verifier.REQUIRED_PATHS)
    assert {
        name for name in builder.DOC_FILES if name.startswith("MC-BRIDGE_User_Manual")
    } == manual_names
    for name in manual_names:
        assert (root / "docs" / name).is_file()
        assert f"(docs/{name})" in readme


def test_release_verifier_rejects_obsolete_numbered_stage_labels(
    tmp_path: Path,
) -> None:
    path = tmp_path / "analysis" / "rebuilds" / "validator.py"
    path.parent.mkdir(parents=True)
    obsolete_label = "Legacy " + "Stage " + "5 validation helper."
    path.write_text(f'"""{obsolete_label}"""\n', encoding="utf-8")
    errors: list[str] = []

    verifier._scan_text_file(tmp_path, path, errors)

    assert any("Obsolete numbered-stage label" in error for error in errors)


def test_release_verifier_rejects_local_paths_in_png_metadata(
    tmp_path: Path,
) -> None:
    relative = "docs/images/dashboard-run-scope-dark.png"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\ntEXt C:\\Users\\example\\capture.png IEND")
    errors: list[str] = []

    verifier._verify_png(tmp_path, relative, errors)

    assert errors == [f"Possible absolute local path in PNG metadata: {relative}"]


def test_release_verifier_rejects_forward_slash_windows_local_paths(
    tmp_path: Path,
) -> None:
    path = tmp_path / "tools" / "private_helper.mjs"
    path.parent.mkdir(parents=True)
    private_path = "C:/" + "Users/example/private/runtime.js"
    path.write_text(
        f'const runtime = "{private_path}";\n',
        encoding="utf-8",
    )
    errors: list[str] = []

    verifier._scan_text_file(tmp_path, path, errors)

    assert errors == [
        "Absolute local path in tools/private_helper.mjs: "
        f"'{private_path}'"
    ]
