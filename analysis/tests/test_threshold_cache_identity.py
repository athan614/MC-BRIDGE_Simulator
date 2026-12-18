"""Threshold-cache identity: every input that changes calibrated statistics must refit."""

from __future__ import annotations

import json
import logging
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import pytest
import yaml

from analysis import core_analysis_backend as core
from src.config_utils import preprocess_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _cfg() -> dict[str, Any]:
    return {
        "N_apt": 200_000_000,
        "binding": {"mode": "reversible", "N_sites": 200_000_000},
        "neurotransmitters": {
            "DA": {"k_on_M_s": 1e5, "k_off_s": 0.015, "q_eff_e": -0.35, "D_m2_s": 4.9e-10, "lambda": 1.6},
            "SERO": {"k_on_M_s": 1e5, "k_off_s": 0.003, "q_eff_e": 0.35, "D_m2_s": 5.3e-10, "lambda": 1.6},
            "CTRL": {"k_on_M_s": 0.0, "k_off_s": 0.0, "q_eff_e": 0.0, "D_m2_s": 4.9e-10, "lambda": 1.6},
        },
        "pipeline": {
            "modulation": "MoSK",
            "Nm_per_symbol": 1000.0,
            "distance_um": 45.0,
            "symbol_period_s": 5.0,
            "use_control_channel": False,
            "enable_isi": False,
        },
        "detection": {
            "decision_window_policy": "fraction_of_ts",
            "decision_window_fraction": 0.6,
            "decision_window_anchor": "tail",
        },
        "noise": {},
        "oect": {},
        "sim": {"dt_s": 0.01, "deterministic_mode": False},
        "_cal_min_seeds": 1,
        "_cal_max_seeds": 1,
        "_cal_min_samples_per_class": 1,
        "_cal_use_policy_window": True,
    }


def _fixed_window(anchor: str, start: float | None = None) -> Callable[[dict], None]:
    def _apply(cfg: dict) -> None:
        cfg["detection"] = {
            "decision_window_policy": "fixed",
            "decision_window_s": 2.0,
            "decision_window_anchor": anchor,
        }
        if start is not None:
            cfg["detection"]["decision_window_start_s"] = start

    return _apply


def _without_binding_sites(n_apt: Any) -> Callable[[dict], None]:
    def _apply(cfg: dict) -> None:
        cfg["binding"].pop("N_sites")
        cfg["N_apt"] = n_apt

    return _apply


MUTATIONS: dict[str, Callable[[dict], None]] = {
    "binding.N_sites": lambda cfg: cfg["binding"].__setitem__("N_sites", 6_000_000),
    "N_apt without binding.N_sites": _without_binding_sites(6_000_000),
    "binding.N_sites_da": lambda cfg: cfg["binding"].__setitem__("N_sites_da", 6_000_000),
    "binding.N_sites_ctrl": lambda cfg: cfg["binding"].__setitem__("N_sites_ctrl", 5),
    "binding.mode": lambda cfg: cfg["binding"].__setitem__("mode", "irreversible_capture"),
    "damkohler": lambda cfg: cfg["neurotransmitters"]["DA"].__setitem__("damkohler", 1.0),
    "enable_molecular_noise": lambda cfg: cfg["pipeline"].__setitem__("enable_molecular_noise", False),
    "deterministic_mode": lambda cfg: cfg["sim"].__setitem__("deterministic_mode", True),
    "warmup_symbols": lambda cfg: cfg["pipeline"].__setitem__("warmup_symbols", 5),
    "decision_window_fraction": lambda cfg: cfg["detection"].__setitem__("decision_window_fraction", 0.9),
    "decision_window_policy": lambda cfg: cfg["detection"].__setitem__("decision_window_policy", "full_ts"),
    "fixed tail window": _fixed_window("tail"),
    "fixed start window": _fixed_window("start"),
    "offset window at 0 s": _fixed_window("offset", 0.0),
    "offset window at 1 s": _fixed_window("offset", 1.0),
}


def _mutated(name: str) -> dict:
    cfg = _cfg()
    MUTATIONS[name](cfg)
    return cfg


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_key_and_file_name_change_with_each_calibration_input(name: str) -> None:
    baseline = _cfg()
    changed = _mutated(name)

    assert core.get_cache_key(changed) != core.get_cache_key(baseline)
    assert core._thresholds_filename(changed).name != core._thresholds_filename(baseline).name


def test_offset_start_alone_changes_the_identity() -> None:
    at_zero = _mutated("offset window at 0 s")
    at_one = _mutated("offset window at 1 s")

    assert core.get_cache_key(at_zero) != core.get_cache_key(at_one)
    assert core._thresholds_filename(at_zero).name != core._thresholds_filename(at_one).name


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (_without_binding_sites(6_000_000), _without_binding_sites(6e6)),
        (_without_binding_sites(6_000_000), _without_binding_sites("6e6")),
        (
            lambda cfg: cfg["detection"].__setitem__("decision_window_policy", "fraction_of_ts"),
            lambda cfg: cfg["detection"].__setitem__("decision_window_policy", "fraction"),
        ),
        (
            lambda cfg: cfg["binding"].__setitem__("mode", "reversible"),
            lambda cfg: cfg["binding"].__setitem__("mode", " Reversible "),
        ),
        (lambda cfg: None, lambda cfg: cfg["pipeline"].__setitem__("warmup_symbols", 0)),
        (lambda cfg: None, lambda cfg: cfg["neurotransmitters"]["DA"].__setitem__("damkohler", 0)),
        (_fixed_window("tail"), _fixed_window("TAIL")),
    ],
)
def test_equivalent_spellings_share_the_identity(first: Callable, second: Callable) -> None:
    cfg_a = _cfg()
    cfg_b = _cfg()
    first(cfg_a)
    second(cfg_b)

    assert core.get_cache_key(cfg_a) == core.get_cache_key(cfg_b)
    assert core._thresholds_filename(cfg_a).name == core._thresholds_filename(cfg_b).name


@pytest.fixture
def calibration_calls(monkeypatch: pytest.MonkeyPatch, tmp_path) -> list[dict]:
    calls: list[dict] = []

    def fake_run_calibration_symbols(cfg, symbol, mode, **_kwargs):
        calls.append(deepcopy(cfg))
        center = 0.0 if int(symbol) == 0 else 10.0
        return {"q_values": [center, center + 0.5]}

    monkeypatch.setattr(core, "run_calibration_symbols", fake_run_calibration_symbols)
    monkeypatch.setattr(core, "calibration_cache", {})
    monkeypatch.setattr(core, "project_root", tmp_path)
    return calls


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_cached_calibration_refits_when_an_input_changes(name: str, calibration_calls: list[dict]) -> None:
    core.calibrate_thresholds_cached(_cfg(), [0])
    assert calibration_calls
    calibration_calls.clear()

    core.calibrate_thresholds_cached(_cfg(), [0])
    assert calibration_calls == []

    core.calibrate_thresholds_cached(_mutated(name), [0])
    assert calibration_calls


def _short_threshold_file(monkeypatch: pytest.MonkeyPatch, tmp_path):
    # One file for every configuration: only the stored identity can tell them apart.
    path = tmp_path / "thresholds_shared.json"
    monkeypatch.setattr(core, "_thresholds_filename", lambda _cfg, _seeds=None: path)
    return path


def test_disk_cache_rejects_a_file_fitted_for_another_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calibration_calls: list[dict]
) -> None:
    path = _short_threshold_file(monkeypatch, tmp_path)

    core.calibrate_thresholds(_cfg(), [0])
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8"))["__meta__"]["calibration_identity_token"]
    calibration_calls.clear()

    core.calibrate_thresholds(_cfg(), [0])
    assert calibration_calls == []

    core.calibrate_thresholds(_mutated("binding.N_sites"), [0])
    assert calibration_calls


@pytest.mark.parametrize("stale_meta", ["without_token", "old_schema"])
def test_disk_cache_refits_files_written_by_older_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calibration_calls: list[dict], stale_meta: str
) -> None:
    path = _short_threshold_file(monkeypatch, tmp_path)
    core.calibrate_thresholds(_cfg(), [0])
    payload = json.loads(path.read_text(encoding="utf-8"))
    if stale_meta == "without_token":
        payload["__meta__"].pop("calibration_identity_token")
    else:
        payload["__meta__"]["version"] = "v6_continuous_sequence_noise"
    path.write_text(json.dumps(payload), encoding="utf-8")
    calibration_calls.clear()

    core.calibrate_thresholds(_cfg(), [0])

    assert calibration_calls


def _seed_ids_used(calls: list[dict]) -> set[int]:
    return {int(cfg["pipeline"]["random_seed"]) for cfg in calls}


@pytest.mark.parametrize(
    ("first", "second"),
    [(list(range(6)), list(range(10))), ([0, 1, 2], [7, 8, 9]), ([0, 1, 2, 3], [0, 1, 2, 4])],
)
def test_calibration_seed_list_changes_the_identity(first: list[int], second: list[int]) -> None:
    cfg = _cfg()
    cfg.pop("_cal_max_seeds")

    assert core.get_cache_key(cfg, first) != core.get_cache_key(cfg, second)
    assert core._thresholds_filename(cfg, first).name != core._thresholds_filename(cfg, second).name
    assert core.get_cache_key(cfg, first) == core.get_cache_key(cfg, tuple(first))


def test_seed_ids_that_calibration_cannot_read_do_not_change_the_identity() -> None:
    cfg = _cfg()  # _cal_max_seeds = 1; the CSK correlation probe reads up to three IDs

    assert core.get_cache_key(cfg, [0, 1, 2]) == core.get_cache_key(cfg, [0, 1, 2, 3, 4])
    assert core.get_cache_key(cfg, [0, 1, 2]) != core.get_cache_key(cfg, [0, 1, 5])


def test_cached_calibration_refits_for_another_seed_list(calibration_calls: list[dict]) -> None:
    core.calibrate_thresholds_cached(_cfg(), [0])
    assert _seed_ids_used(calibration_calls) == {0}
    calibration_calls.clear()

    core.calibrate_thresholds_cached(_cfg(), [0])
    assert calibration_calls == []

    core.calibrate_thresholds_cached(_cfg(), [7])
    assert _seed_ids_used(calibration_calls) == {7}


def test_disk_cache_refits_for_another_seed_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calibration_calls: list[dict]
) -> None:
    path = _short_threshold_file(monkeypatch, tmp_path)
    core.calibrate_thresholds(_cfg(), [0])
    assert json.loads(path.read_text(encoding="utf-8"))["__meta__"]["calibration_seed_ids"] == [0]
    calibration_calls.clear()

    core.calibrate_thresholds(_cfg(), [0])
    assert calibration_calls == []

    core.calibrate_thresholds(_cfg(), [7])
    assert _seed_ids_used(calibration_calls) == {7}


def _default_cfg() -> dict[str, Any]:
    payload = yaml.safe_load((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    return preprocess_config(payload)


def _readable_prefix(name: str) -> str:
    return name.rsplit("_", 1)[0]


def test_default_configuration_threshold_file_name_is_short() -> None:
    cfg = _default_cfg()
    pipeline = cfg["pipeline"]

    name = core._thresholds_filename(cfg, list(range(10))).name

    assert len(name) < 120
    assert len(_readable_prefix(name)) <= 70
    assert name.startswith(
        f"thresholds_{str(pipeline['modulation']).lower()}_Nm{float(pipeline['Nm_per_symbol']):.0f}"
        f"_d{float(pipeline['distance_um']):.0f}um_Ts{float(pipeline['symbol_period_s']):.3g}_"
    )
    assert core.TRANSPORT_MODEL_VERSION in name
    assert name.endswith(".json")


def test_threshold_file_of_the_default_configuration_is_saved_and_loaded(
    calibration_calls: list[dict], tmp_path
) -> None:
    cfg = _default_cfg()
    cfg["pipeline"].update({"modulation": "MoSK", "enable_isi": False, "use_control_channel": False})

    core.calibrate_thresholds(cfg, [0])
    calibration_calls.clear()
    core.calibrate_thresholds(cfg, [0])

    assert calibration_calls == []
    saved = sorted((tmp_path / "results" / "data").glob("thresholds_*.json"))
    assert [path.name for path in saved] == [core._thresholds_filename(cfg, [0]).name]
    meta = json.loads(saved[0].read_text(encoding="utf-8"))["__meta__"]
    assert meta["threshold_file_identity"] == core._threshold_file_identity(cfg, [0])
    # The identity is longer than the 255 characters a file name may have on Windows.
    assert len(meta["threshold_file_identity"]) > 255


FILE_NAME_INPUTS: dict[str, Callable[[dict], None]] = {
    "symbol period": lambda cfg: cfg["pipeline"].__setitem__("symbol_period_s", 6.0),
    "molecule budget": lambda cfg: cfg["pipeline"].__setitem__("Nm_per_symbol", 2000.0),
    "distance": lambda cfg: cfg["pipeline"].__setitem__("distance_um", 60.0),
    "guard factor": lambda cfg: cfg["pipeline"].__setitem__("guard_factor", 0.3),
    "CSK target": lambda cfg: cfg["pipeline"].__setitem__("csk_target_channel", "SERO"),
    "CSK level scheme": lambda cfg: cfg["pipeline"].__setitem__("csk_level_scheme", "geometric"),
    "CSK combiner": lambda cfg: cfg["pipeline"].__setitem__("csk_combiner", "leakage"),
    "channel profile": lambda cfg: cfg["pipeline"].__setitem__("channel_profile", "dual"),
    "control channel": lambda cfg: cfg["pipeline"].__setitem__("use_control_channel", True),
    "correlation mode": lambda cfg: cfg.__setitem__("_correlation_mode", "measured"),
    "calibration symbols": lambda cfg: cfg.__setitem__("_cal_symbols_per_seed", 50),
    "calibration ISI": lambda cfg: cfg["pipeline"].__setitem__("enable_isi", True),
    "decision window": lambda cfg: cfg["detection"].__setitem__("decision_window_s", 3.0),
    "transconductance": lambda cfg: cfg["oect"].__setitem__("gm_S", 0.01),
    "noise": lambda cfg: cfg["noise"].__setitem__("sample_rate_Hz", 256.0),
    "transmitter name": lambda cfg: cfg["neurotransmitters"]["DA"].__setitem__("name", "dopamine"),
    "transmitter diffusion": lambda cfg: cfg["neurotransmitters"]["SERO"].__setitem__("D_m2_s", 6e-10),
    "site count": MUTATIONS["binding.N_sites"],
}


@pytest.mark.parametrize("name", sorted(FILE_NAME_INPUTS))
def test_each_identity_input_changes_the_short_file_name(name: str) -> None:
    baseline = _cfg()
    changed = _cfg()
    FILE_NAME_INPUTS[name](changed)

    assert core._thresholds_filename(changed, [0]).name != core._thresholds_filename(baseline, [0]).name


def test_equal_readable_prefixes_never_share_thresholds(
    monkeypatch: pytest.MonkeyPatch, calibration_calls: list[dict]
) -> None:
    cfg_a = _cfg()
    cfg_b = _cfg()
    cfg_b["pipeline"]["guard_factor"] = 0.3
    name_a = core._thresholds_filename(cfg_a, [0]).name
    name_b = core._thresholds_filename(cfg_b, [0]).name
    assert _readable_prefix(name_a) == _readable_prefix(name_b)
    assert name_a != name_b

    # Force the hash to collide as well: the identity stored in the file must keep them apart.
    monkeypatch.setattr(core, "_threshold_identity_digest", lambda _identity: "0" * 16)
    assert core._thresholds_filename(cfg_a, [0]) == core._thresholds_filename(cfg_b, [0])
    core.calibrate_thresholds(cfg_a, [0])
    calibration_calls.clear()
    core.calibrate_thresholds(cfg_a, [0])
    assert calibration_calls == []

    core.calibrate_thresholds(cfg_b, [0])

    assert calibration_calls


def test_failed_threshold_save_logs_a_warning_and_keeps_the_memory_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calibration_calls: list[dict], caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the threshold folder should be", encoding="utf-8")
    target = blocker / "thresholds.json"
    monkeypatch.setattr(core, "_thresholds_filename", lambda _cfg, _seeds=None: target)

    with caplog.at_level(logging.WARNING, logger=core.__name__):
        thresholds = core.calibrate_thresholds_cached(_cfg(), [0])

    assert math.isfinite(float(thresholds["mosk_threshold"]))
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("not saved" in message and str(target) in message for message in warnings)
    calibration_calls.clear()
    assert core.calibrate_thresholds_cached(_cfg(), [0])["mosk_threshold"] == thresholds["mosk_threshold"]
    assert calibration_calls == []
