"""Regression tests for artifact validation, quarantine, and health reporting."""

from pathlib import Path

from analysis.common import artifact_health


def test_validate_csv_artifact_flags_malformed_result_csv(tmp_path) -> None:
    csv_path = tmp_path / "lod_vs_distance_csk.csv"
    csv_path.write_text(
        "distance_um,lod_nm\n25,1000\n50,1400,extra\n",
        encoding="utf-8",
    )

    df, report = artifact_health.validate_csv_artifact(csv_path, kind="result")

    assert report.status == "corrupt"
    assert report.skipped_rows >= 1
    assert report.preview_safe is True
    assert len(df) == 1


def test_validate_csv_artifact_can_bound_preview_rows(tmp_path, monkeypatch) -> None:
    csv_path = tmp_path / "ser_vs_nm_hybrid.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n200,0.2\n300,0.3\n", encoding="utf-8")
    real_read_csv = artifact_health.pd.read_csv
    seen_nrows: list[int | None] = []

    def _recording_read_csv(*args, **kwargs):
        seen_nrows.append(kwargs.get("nrows"))
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(artifact_health.pd, "read_csv", _recording_read_csv)

    df, report = artifact_health.validate_csv_artifact(csv_path, kind="result", max_preview_rows=1)

    assert seen_nrows == [1]
    assert len(df) == 1
    assert "Preview limited to first 1 row(s)." in report.details


def test_validate_json_artifact_flags_corrupt_json(tmp_path) -> None:
    json_path = tmp_path / "thresholds_csk.json"
    json_path.write_text("{bad json", encoding="utf-8")

    payload, report = artifact_health.validate_json_artifact(json_path, kind="cache")

    assert payload is None
    assert report.status == "corrupt"
    assert "could not be parsed" in report.summary.lower()


def test_validate_csv_artifact_refuses_reparse_or_symlink_path(tmp_path, monkeypatch) -> None:
    csv_path = tmp_path / "ser_vs_nm_csk.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    monkeypatch.setattr(artifact_health, "_is_reparse_or_symlink", lambda path: Path(path) == csv_path)

    df, report = artifact_health.validate_csv_artifact(csv_path, kind="result")

    assert df.empty
    assert report.status == "warning"
    assert report.preview_safe is False
    assert "symlink or reparse point" in report.summary


def test_validate_json_artifact_refuses_reparse_or_symlink_path(tmp_path, monkeypatch) -> None:
    json_path = tmp_path / "thresholds_csk.json"
    json_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(artifact_health, "_is_reparse_or_symlink", lambda path: Path(path) == json_path)

    payload, report = artifact_health.validate_json_artifact(json_path, kind="cache")

    assert payload is None
    assert report.status == "warning"
    assert report.preview_safe is False
    assert "symlink or reparse point" in report.summary


def test_quarantine_artifact_bundle_moves_files_under_results_quarantine(tmp_path) -> None:
    project_root = tmp_path / "repo"
    data_dir = project_root / "results" / "data"
    data_dir.mkdir(parents=True)
    csv_path = data_dir / "ser_vs_nm_csk.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")

    result = artifact_health.quarantine_artifact_bundle(
        [csv_path],
        project_root=project_root,
        reason="test_quarantine",
        details={"source": "unit_test"},
    )

    assert not csv_path.exists()
    assert result["quarantined"]
    quarantined_path = Path(result["quarantined"][0])
    assert "results\\quarantine" in str(quarantined_path) or "results/quarantine" in str(quarantined_path)
    assert quarantined_path.exists()
    assert quarantined_path.with_name(quarantined_path.name + ".quarantine.json").exists()
