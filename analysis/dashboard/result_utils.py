"""Translate heterogeneous result tables into stable plotting controls.

Dataset interpretation belongs here rather than in Streamlit callbacks. New result
schemas can extend axis profiles and series rules while the view layer continues to
work with normalized options and frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import pandas as pd


@dataclass(frozen=True)
class PlotRowControl:
    """Resolved row-plotting control state for the dashboard Matplotlib lab."""

    row_limit: int
    min_value: int | None = None
    max_value: int | None = None
    value: int | None = None
    step: int | None = None

    @property
    def uses_slider(self) -> bool:
        return (
            self.min_value is not None
            and self.max_value is not None
            and self.value is not None
            and self.step is not None
            and self.max_value > self.min_value
        )


def build_matplotlib_row_control(
    row_count: int,
    *,
    cap: int = 5000,
    default_rows: int = 1500,
) -> PlotRowControl:
    """Return a Streamlit-safe row selector configuration."""
    row_limit = max(0, min(int(row_count), int(cap)))
    if row_limit <= 1:
        return PlotRowControl(row_limit=row_limit)

    if row_limit <= 200:
        step = 1
    elif row_limit <= 1000:
        step = 25
    else:
        step = 100

    return PlotRowControl(
        row_limit=row_limit,
        min_value=1,
        max_value=row_limit,
        value=min(row_limit, int(default_rows)),
        step=step,
    )


@dataclass(frozen=True)
class AxisProfile:
    """Resolved axis defaults for a recognized dashboard result dataset."""

    kind: str
    title: str
    default_x: str | None
    default_y: str | None
    default_color: str | None
    common_x: tuple[str, ...]
    common_y: tuple[str, ...]
    common_color: tuple[str, ...]
    official: bool = False


@dataclass(frozen=True)
class AxisOptionSets:
    """Dropdown option lists for the CSV Lab axis selectors."""

    x: tuple[str, ...]
    y: tuple[str, ...]
    color: tuple[str, ...]


_NONE_OPTION = "None"
_SOURCE_DATASET_COLUMN = "source_dataset"
SERIES_LABEL_COLUMN = "__series_label"

_AXIS_LABELS: Mapping[str, str] = {
    "Nm": "Molecules per symbol, N_m",
    "Nm_per_symbol": "Molecules per symbol, N_m",
    "pipeline.Nm_per_symbol": "Pipeline molecules per symbol, N_m",
    "pipeline_Nm_per_symbol": "Pipeline molecules per symbol, N_m",
    "distance_um": "Distance (um)",
    "pipeline.distance_um": "Pipeline distance (um)",
    "pipeline_distance_um": "Pipeline distance (um)",
    "ser": "Symbol error rate",
    "SER": "Symbol error rate",
    "ser_at_lod": "SER at LoD",
    "lod_nm": "Limit of detection, N_m",
    "snr_db": "SNR (dB)",
    "snr_dB": "SNR (dB)",
    "data_rate_bps": "Data rate (bit/s)",
    "R_eff_bps": "Effective bit rate (bit/s)",
    "symbol_period_s": "Symbol period, T_s (s)",
    "Ts_multiplier": "Symbol-period multiplier",
    "guard_factor": "Guard factor",
    "pipeline.guard_factor": "Pipeline guard factor",
    "best_guard_factor": "Best guard factor",
    "guard_penalty_db": "Guard penalty (dB)",
    "max_irt_bps": "Max information rate (bit/s)",
    "gm_S": "OECT transconductance, g_m (S)",
    "C_tot_F": "OECT total capacitance, C_tot (F)",
    "alpha_H": "Hooge coefficient",
    "param_type": "Swept parameter",
    "param_value": "Swept value",
    "parameter_value": "Swept value",
    "x_value": "Panel x-value",
    "delta_over_sigma_min": "Minimum separation / noise",
    "delta_over_sigma_mosk": "MoSK separation / noise",
    "delta_over_sigma_csk_min": "CSK minimum separation / noise",
    "delta_over_sigma_amp": "Amplitude separation / noise",
    "capacity_bits_per_symbol": "Information-retention proxy (bit/symbol)",
    "capacity_bps": "Time-normalized retention proxy (bit/s)",
    "soft_mi_proxy_bits_per_symbol": "Soft-MI proxy (bit/symbol)",
    "soft_mi_proxy_bits_per_s": "Soft-MI proxy (bit/s)",
    "I_soft_bits": "Soft information (bits)",
    "use_ctrl": "CTRL reference",
    "mode": "Mode",
    "modulation": "Modulation",
    "correlation_mode": "Correlation model",
    "enable_isi": "ISI enabled",
    "isi_enabled": "ISI enabled",
    "metric": "Metric",
    "study": "Study",
    "sweep_param": "Sweep parameter",
    "value": "Sweep value",
    "T_K": "Temperature (K)",
    "D_scale": "Diffusion scale",
    "koff_scale": "k_off scale",
    "kon_scale": "k_on scale",
    "rho_corr": "Noise correlation, rho",
    "rho_post": "Post-CTRL correlation, rho",
    "alpha_scale": "Alpha scale",
    "ser_eval": "Evaluation SER",
    "delta_snr_db": "Delta SNR (dB)",
    "delta_ser": "Delta SER",
    "ser_ratio": "SER ratio",
    "panel": "Panel",
    _SOURCE_DATASET_COLUMN: "Dataset",
    SERIES_LABEL_COLUMN: "Series",
}

_DATASET_KIND_TOKENS: tuple[tuple[str, str], ...] = (
    ("ser_snr_vs_distance", "ser_snr_vs_distance"),
    ("lod_vs_distance", "lod_vs_distance"),
    ("ser_vs_nm", "ser_vs_nm"),
    ("noise_only", "noise_only"),
    ("device_fom", "device_fom"),
    ("guard_frontier", "guard_frontier"),
    ("guard_tradeoff", "guard_tradeoff"),
    ("isi_tradeoff", "isi_tradeoff"),
    ("isi_grid", "isi_tradeoff"),
    ("snr_vs_ts", "snr_vs_ts"),
    ("snr_panels_summary", "snr_vs_ts"),
    ("stage09_parts", "snr_vs_ts"),
    ("capacity_bounds", "capacity"),
    ("hybrid_hds_grid", "hybrid_hds_grid"),
    ("sensitivity_", "sensitivity"),
)

_PROFILE_SPECS: Mapping[str, Mapping[str, tuple[str, ...] | str]] = {
    "ser_vs_nm": {
        "title": "SER vs Molecules",
        "x": ("Nm_per_symbol", "pipeline.Nm_per_symbol", "pipeline_Nm_per_symbol", "Nm"),
        "y": ("ser", "SER", "snr_db", "R_eff_bps"),
        "color": ("use_ctrl", "mode", "correlation_mode", _SOURCE_DATASET_COLUMN),
        "common_x": ("Nm_per_symbol", "pipeline.Nm_per_symbol", "pipeline_Nm_per_symbol", "Nm", "distance_um"),
        "common_y": ("ser", "SER", "snr_db", "R_eff_bps", "ser_ci_low", "ser_ci_high"),
        "common_color": ("use_ctrl", "mode", "correlation_mode", _SOURCE_DATASET_COLUMN),
    },
    "lod_vs_distance": {
        "title": "LoD vs Distance",
        "x": ("distance_um", "pipeline.distance_um", "pipeline_distance_um"),
        "y": ("lod_nm", "data_rate_bps", "ser_at_lod"),
        "color": ("use_ctrl", "mode", "correlation_mode", _SOURCE_DATASET_COLUMN),
        "common_x": ("distance_um", "pipeline.distance_um", "pipeline_distance_um", "symbol_period_s"),
        "common_y": ("lod_nm", "ser_at_lod", "data_rate_bps", "data_rate_ci_low", "data_rate_ci_high"),
        "common_color": ("use_ctrl", "mode", "correlation_mode", _SOURCE_DATASET_COLUMN),
    },
    "ser_snr_vs_distance": {
        "title": "SER/SNR vs Distance",
        "x": ("distance_um", "pipeline.distance_um", "pipeline_distance_um"),
        "y": ("ser", "SER", "snr_db", "R_eff_bps"),
        "color": ("use_ctrl", "mode", "correlation_mode", _SOURCE_DATASET_COLUMN),
        "common_x": ("distance_um", "pipeline.distance_um", "pipeline_distance_um", "Nm_per_symbol"),
        "common_y": ("ser", "SER", "snr_db", "R_eff_bps", "ser_ci_low", "ser_ci_high"),
        "common_color": ("use_ctrl", "mode", "correlation_mode", _SOURCE_DATASET_COLUMN),
    },
    "noise_only": {
        "title": "Noise Sweep",
        "x": ("value", "sweep_param"),
        "y": ("noise_sigma_I_diff", "noise_sigma_single", "noise_sigma_thermal", "noise_sigma_flicker", "noise_sigma_drift", "snr_db"),
        "color": ("sweep_param", "use_ctrl", "mode", _SOURCE_DATASET_COLUMN),
        "common_x": ("value", "sweep_param"),
        "common_y": (
            "noise_sigma_I_diff",
            "noise_sigma_single",
            "noise_sigma_thermal",
            "noise_sigma_flicker",
            "noise_sigma_drift",
            "noise_rho_measured",
            "snr_db",
        ),
        "common_color": ("sweep_param", "use_ctrl", "mode", _SOURCE_DATASET_COLUMN),
    },
    "device_fom": {
        "title": "Device FoM",
        "x": ("param_value", "gm_S", "C_tot_F", "alpha_H", "distance_um"),
        "y": (
            "delta_over_sigma_min",
            "delta_over_sigma_mosk",
            "delta_over_sigma_csk_min",
            "delta_over_sigma_amp",
            "snr_db",
            "ser",
            "SER",
            "lod_nm",
            "data_rate_bps",
        ),
        "color": ("param_type", "use_ctrl", "mode", "metric", _SOURCE_DATASET_COLUMN),
        "common_x": ("param_value", "gm_S", "C_tot_F", "alpha_H", "distance_um"),
        "common_y": (
            "delta_over_sigma_min",
            "delta_over_sigma_mosk",
            "delta_over_sigma_csk_min",
            "delta_over_sigma_amp",
            "snr_db",
            "ser",
            "SER",
            "lod_nm",
            "data_rate_bps",
            "noise_sigma_I_diff",
        ),
        "common_color": ("param_type", "use_ctrl", "mode", "metric", _SOURCE_DATASET_COLUMN),
    },
    "guard_frontier": {
        "title": "Guard Frontier",
        "x": ("distance_um", "guard_factor", "pipeline.guard_factor"),
        "y": ("best_guard_factor", "max_irt_bps", "guard_factor", "data_rate_bps", "ser", "SER", "snr_db"),
        "color": ("use_ctrl", "mode", "correlation_mode", _SOURCE_DATASET_COLUMN),
        "common_x": ("distance_um", "guard_factor", "pipeline.guard_factor", "symbol_period_s"),
        "common_y": (
            "best_guard_factor",
            "max_irt_bps",
            "guard_factor",
            "data_rate_bps",
            "ser",
            "SER",
            "snr_db",
            "guard_penalty_db",
        ),
        "common_color": ("use_ctrl", "mode", "correlation_mode", _SOURCE_DATASET_COLUMN),
    },
    "guard_tradeoff": {
        "title": "Guard Tradeoff",
        "x": ("guard_factor", "pipeline.guard_factor", "symbol_period_s", "distance_um"),
        "y": ("ser", "SER", "snr_db", "data_rate_bps", "guard_penalty_db"),
        "color": ("distance_um", "use_ctrl", "mode", _SOURCE_DATASET_COLUMN),
        "common_x": ("guard_factor", "pipeline.guard_factor", "symbol_period_s", "distance_um"),
        "common_y": ("ser", "SER", "snr_db", "data_rate_bps", "guard_penalty_db"),
        "common_color": ("distance_um", "use_ctrl", "mode", _SOURCE_DATASET_COLUMN),
    },
    "isi_tradeoff": {
        "title": "ISI Tradeoff",
        "x": ("symbol_period_s", "Ts_multiplier", "guard_factor", "distance_um"),
        "y": ("ser", "SER", "snr_db", "data_rate_bps", "isi_overlap_ratio"),
        "color": ("distance_um", "use_ctrl", "mode", "enable_isi", "isi_enabled", _SOURCE_DATASET_COLUMN),
        "common_x": ("symbol_period_s", "Ts_multiplier", "guard_factor", "distance_um"),
        "common_y": ("ser", "SER", "snr_db", "data_rate_bps", "isi_overlap_ratio", "isi_ratio_mean"),
        "common_color": ("distance_um", "use_ctrl", "mode", "enable_isi", "isi_enabled", _SOURCE_DATASET_COLUMN),
    },
    "sensitivity": {
        "title": "Sensitivity",
        "x": (
            "T_K",
            "D_scale",
            "koff_scale",
            "kon_scale",
            "rho_corr",
            "rho_post",
            "gm_S",
            "C_tot_F",
            "alpha_scale",
            "value",
            "sweep_value",
            "parameter_value",
            "distance_um",
            "Nm_per_symbol",
        ),
        "y": (
            "lod_nm",
            "ser_eval",
            "ser",
            "SER",
            "snr_amp_db_actual",
            "snr_mosk_db_actual",
            "snr_db",
            "snr_q_db",
            "snr_i_db",
            "delta_snr_db",
            "delta_ser",
            "ser_ratio",
            "data_rate_bps",
        ),
        "color": ("study", "metric", "mode", "use_ctrl", "kon_scale", "C_tot_F", "rho_post", "alpha_scale", _SOURCE_DATASET_COLUMN),
        "common_x": (
            "T_K",
            "D_scale",
            "koff_scale",
            "kon_scale",
            "rho_corr",
            "rho_post",
            "gm_S",
            "C_tot_F",
            "alpha_scale",
            "value",
            "sweep_value",
            "parameter_value",
            "distance_um",
            "Nm_per_symbol",
        ),
        "common_y": (
            "lod_nm",
            "ser_eval",
            "ser",
            "SER",
            "snr_amp_db_actual",
            "snr_mosk_db_actual",
            "snr_db",
            "snr_q_db",
            "snr_i_db",
            "delta_snr_db",
            "delta_ser",
            "ser_ratio",
            "data_rate_bps",
        ),
        "common_color": ("study", "metric", "mode", "use_ctrl", "kon_scale", "C_tot_F", "rho_post", "alpha_scale", _SOURCE_DATASET_COLUMN),
    },
    "snr_vs_ts": {
        "title": "Timing Sweep",
        "x": ("symbol_period_s", "Ts_multiplier", "x_value"),
        "y": ("snr_db", "ser", "SER", "data_rate_bps", "R_eff_bps"),
        "color": (
            "panel",
            "enable_isi",
            "isi_enabled",
            "use_ctrl",
            "mode",
            "distance_um",
            "correlation_mode",
            _SOURCE_DATASET_COLUMN,
        ),
        "common_x": ("symbol_period_s", "Ts_multiplier", "x_value", "distance_um", "Nm_per_symbol"),
        "common_y": ("snr_db", "ser", "SER", "data_rate_bps", "R_eff_bps", "isi_overlap_ratio"),
        "common_color": (
            "panel",
            "enable_isi",
            "isi_enabled",
            "use_ctrl",
            "mode",
            "distance_um",
            "correlation_mode",
            _SOURCE_DATASET_COLUMN,
        ),
    },
    "capacity": {
        "title": "Information-retention proxy",
        "x": ("distance_um", "Nm_per_symbol", "symbol_period_s", "mode"),
        "y": ("capacity_bits_per_symbol", "capacity_bps", "soft_mi_proxy_bits_per_symbol", "soft_mi_proxy_bits_per_s", "I_soft_bits"),
        "color": ("mode", "use_ctrl", "correlation_mode", "enable_isi", "isi_enabled", _SOURCE_DATASET_COLUMN),
        "common_x": ("distance_um", "Nm_per_symbol", "symbol_period_s", "mode"),
        "common_y": (
            "capacity_bits_per_symbol",
            "capacity_bps",
            "soft_mi_proxy_bits_per_symbol",
            "soft_mi_proxy_bits_per_s",
            "I_soft_bits",
        ),
        "common_color": ("mode", "use_ctrl", "correlation_mode", "enable_isi", "isi_enabled", _SOURCE_DATASET_COLUMN),
    },
    "hybrid_hds_grid": {
        "title": "Hybrid HDS Grid",
        "x": ("distance_um", "Nm_per_symbol", "pipeline.Nm_per_symbol", "pipeline_Nm_per_symbol"),
        "y": ("Nm_per_symbol", "pipeline.Nm_per_symbol", "pipeline_Nm_per_symbol", "ser", "SER", "lod_nm", "snr_db"),
        "color": ("use_ctrl", "metric", "mode", _SOURCE_DATASET_COLUMN),
        "common_x": ("distance_um", "Nm_per_symbol", "pipeline.Nm_per_symbol", "pipeline_Nm_per_symbol"),
        "common_y": (
            "Nm_per_symbol",
            "pipeline.Nm_per_symbol",
            "pipeline_Nm_per_symbol",
            "ser",
            "SER",
            "lod_nm",
            "snr_db",
            "data_rate_bps",
            "hybrid_bits_per_symbol_total",
        ),
        "common_color": ("use_ctrl", "metric", "mode", _SOURCE_DATASET_COLUMN),
    },
}

_GENERIC_X_CANDIDATES = (
    "param_value",
    "parameter_value",
    "x_value",
    "distance_um",
    "Nm_per_symbol",
    "pipeline.Nm_per_symbol",
    "pipeline_Nm_per_symbol",
    "Nm",
    "symbol_period_s",
    "Ts_multiplier",
    "guard_factor",
    "gm_S",
    "C_tot_F",
    "alpha_H",
    "value",
)
_GENERIC_Y_CANDIDATES = (
    "delta_over_sigma_min",
    "best_guard_factor",
    "max_irt_bps",
    "ser",
    "SER",
    "lod_nm",
    "snr_db",
    "snr_dB",
    "data_rate_bps",
    "R_eff_bps",
    "capacity_bits_per_symbol",
    "capacity_bps",
    "soft_mi_proxy_bits_per_symbol",
    "soft_mi_proxy_bits_per_s",
    "I_soft_bits",
)
_GENERIC_COLOR_CANDIDATES = (
    "use_ctrl",
    "mode",
    "modulation",
    "correlation_mode",
    "enable_isi",
    "isi_enabled",
    "study",
    "metric",
    "sweep_param",
    _SOURCE_DATASET_COLUMN,
)
_SERIES_SEMANTIC_COLUMNS = ("mode", "use_ctrl", "correlation_mode", "enable_isi", "isi_enabled")
_CTRL_BRANCH_RE = re.compile(r"__(ctrl|noctrl)(?P<tail>[^/\\]*)\.csv$", re.IGNORECASE)


def axis_label(column: str) -> str:
    """Return a friendly label for a raw result column name."""
    return _AXIS_LABELS.get(str(column), str(column))


def sort_dataset_records(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Sort official datasets alphabetically while pushing internal staging shards last."""

    def _key(item: Mapping[str, Any]) -> tuple[int, str]:
        relative_path = str(item.get("relative_path") or item.get("name") or "")
        normalized = relative_path.replace("\\", "/").casefold()
        is_staging = "/.staging/" in normalized or normalized.startswith(".staging/")
        return (1 if is_staging else 0, normalized)

    return sorted(records, key=_key)


def dataset_kind_from_name(source_name: str, stage_ids: Sequence[int] = ()) -> str:
    """Infer the dashboard dataset kind from official output naming and stage metadata."""
    candidate = str(source_name or "").replace("\\", "/").casefold()
    for token, kind in _DATASET_KIND_TOKENS:
        if token in candidate:
            return kind
    stage_set = {int(stage_id) for stage_id in stage_ids if stage_id is not None}
    if 1 in stage_set:
        return "ser_vs_nm"
    if 2 in stage_set:
        return "lod_vs_distance"
    if 3 in stage_set:
        return "device_fom"
    if 4 in stage_set:
        return "guard_frontier"
    if 8 in stage_set:
        return "sensitivity"
    if 9 in stage_set:
        return "snr_vs_ts"
    if 10 in stage_set:
        return "capacity"
    if 12 in stage_set:
        return "hybrid_hds_grid"
    return "generic"


def candidate_color_columns(df: pd.DataFrame, *, max_unique: int = 16) -> list[str]:
    """Return low-cardinality columns that can actually split a plot into groups."""
    columns: list[str] = []
    for column in df.columns:
        try:
            unique_count = int(df[column].nunique(dropna=False))
        except TypeError:
            continue
        if 1 < unique_count <= max_unique:
            columns.append(str(column))
    return columns


def resolve_axis_profile(
    df: pd.DataFrame,
    *,
    source_name: str = "",
    stage_ids: Sequence[int] = (),
) -> AxisProfile:
    """Resolve official-output axis defaults with a generic fallback."""
    columns = tuple(str(column) for column in df.columns)
    numeric_columns = tuple(str(column) for column in df.select_dtypes(include="number").columns)
    varied_columns = _varied_columns(df)
    color_columns = tuple(candidate_color_columns(df))
    kind = dataset_kind_from_name(source_name, stage_ids)
    spec = _PROFILE_SPECS.get(kind)

    if spec is None:
        default_x = _first_existing_varied(_GENERIC_X_CANDIDATES, columns, varied_columns) or _first_numeric_varied(
            numeric_columns, varied_columns
        )
        default_y = _first_existing(_GENERIC_Y_CANDIDATES, numeric_columns) or _first_existing(
            (column for column in numeric_columns if column != default_x),
            numeric_columns,
        )
        default_color = _first_existing(_GENERIC_COLOR_CANDIDATES, color_columns)
        common_x = _dedupe_existing((*_GENERIC_X_CANDIDATES, *(numeric_columns[:6])), columns)
        common_y = _dedupe_existing((*_GENERIC_Y_CANDIDATES, *(numeric_columns[:8])), numeric_columns)
        common_color = _dedupe_existing(_GENERIC_COLOR_CANDIDATES, color_columns)
        return AxisProfile(
            kind="generic",
            title="Generic CSV",
            default_x=default_x,
            default_y=default_y,
            default_color=default_color,
            common_x=_ensure_option(common_x, default_x),
            common_y=_ensure_option(common_y, default_y),
            common_color=_ensure_option(common_color, default_color),
            official=False,
        )

    default_x = _first_existing_varied(_spec_tuple(spec, "x"), columns, varied_columns) or _first_existing(
        _spec_tuple(spec, "x"), columns
    )
    default_y = _first_existing(_spec_tuple(spec, "y"), numeric_columns) or _first_existing(
        (column for column in numeric_columns if column != default_x),
        numeric_columns,
    )
    default_color = _first_existing(_spec_tuple(spec, "color"), color_columns)
    common_x = _dedupe_existing(_spec_tuple(spec, "common_x"), columns)
    common_y = _dedupe_existing(_spec_tuple(spec, "common_y"), numeric_columns)
    common_color = _dedupe_existing(_spec_tuple(spec, "common_color"), color_columns)
    return AxisProfile(
        kind=kind,
        title=str(spec.get("title", kind)),
        default_x=default_x,
        default_y=default_y,
        default_color=default_color,
        common_x=_ensure_option(common_x, default_x),
        common_y=_ensure_option(common_y, default_y),
        common_color=_ensure_option(common_color, default_color),
        official=True,
    )


def build_axis_option_sets(
    profile: AxisProfile,
    *,
    column_names: Sequence[str],
    numeric_columns: Sequence[str],
    color_columns: Sequence[str],
    expert: bool,
) -> AxisOptionSets:
    """Build selector options from a resolved profile."""
    if expert:
        x_options = tuple(str(column) for column in column_names)
        y_options = tuple(str(column) for column in (numeric_columns or column_names))
        color_options = (_NONE_OPTION, *tuple(str(column) for column in color_columns))
    else:
        x_options = profile.common_x or tuple(str(column) for column in column_names[:1])
        y_options = profile.common_y or tuple(str(column) for column in (numeric_columns[:1] or column_names[:1]))
        color_options = (_NONE_OPTION, *profile.common_color)

    return AxisOptionSets(
        x=_ensure_option(x_options, profile.default_x),
        y=_ensure_option(y_options, profile.default_y),
        color=_ensure_option(color_options, profile.default_color, none_first=True),
    )


def ctrl_pair_relative_path(relative_path: str) -> str | None:
    """Return the matching CTRL branch path for a branch CSV path, if recognizable."""
    text = str(relative_path)
    match = _CTRL_BRANCH_RE.search(text)
    if not match:
        return None
    replacement = "__noctrl" if match.group(1).casefold() == "ctrl" else "__ctrl"
    return f"{text[:match.start()]}{replacement}{match.group('tail')}.csv"


def find_ctrl_pair_record(
    records: Sequence[Mapping[str, Any]],
    selected: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    """Find the matching CTRL-on/off branch record for a selected dataset record."""
    pair_path = ctrl_pair_relative_path(str(selected.get("relative_path") or ""))
    if pair_path is None:
        return None
    by_relative = {str(record.get("relative_path")): record for record in records}
    return by_relative.get(pair_path)


def combine_dataset_frames(
    frame_pairs: Sequence[tuple[str, pd.DataFrame]],
    *,
    source_column: str = _SOURCE_DATASET_COLUMN,
) -> pd.DataFrame:
    """Concatenate selected datasets while preserving source identity."""
    frames: list[pd.DataFrame] = []
    for source_name, frame in frame_pairs:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        local = frame.copy()
        local[source_column] = str(source_name)
        frames.append(local)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def with_series_label(
    df: pd.DataFrame,
    *,
    source_column: str = _SOURCE_DATASET_COLUMN,
    label_column: str = SERIES_LABEL_COLUMN,
) -> pd.DataFrame:
    """Add a stable series label that prevents unrelated rows from being joined as one line."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()

    series_columns = _series_columns(df, source_column=source_column)
    labelled = df.copy()
    if not series_columns:
        labelled[label_column] = "All"
        return labelled

    labelled[label_column] = [
        " | ".join(_format_series_part(column, row[column]) for column in series_columns)
        for _, row in labelled.iterrows()
    ]
    return labelled


def _series_columns(df: pd.DataFrame, *, source_column: str) -> tuple[str, ...]:
    semantic_columns = tuple(column for column in _SERIES_SEMANTIC_COLUMNS if _column_varies(df, column))
    if not _column_varies(df, source_column):
        return semantic_columns
    if not semantic_columns:
        return (source_column,)
    if any(_column_has_missing(df, column) for column in semantic_columns):
        return (*semantic_columns, source_column)
    try:
        source_counts = df.groupby(list(semantic_columns), dropna=False)[source_column].nunique(dropna=False)
    except (KeyError, TypeError, ValueError):
        return (*semantic_columns, source_column)
    if not source_counts.empty and int(source_counts.max()) > 1:
        return (*semantic_columns, source_column)
    return semantic_columns


def _format_series_part(column: str, value: Any) -> str:
    if _is_missing(value):
        return f"{axis_label(column)}: missing"
    if column == "use_ctrl":
        return "CTRL on" if _truthy(value) else "CTRL off"
    if column in {"enable_isi", "isi_enabled"}:
        return "ISI on" if _truthy(value) else "ISI off"
    if column == _SOURCE_DATASET_COLUMN:
        return Path(str(value)).name
    return str(value)


def _truthy(value: Any) -> bool:
    if _is_missing(value):
        return False
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "y", "on", "ctrl", "ctrl on"}
    return bool(value)


def _is_missing(value: Any) -> bool:
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    try:
        return bool(missing)
    except (TypeError, ValueError):
        return False


def _spec_tuple(spec: Mapping[str, tuple[str, ...] | str], key: str) -> tuple[str, ...]:
    value = spec.get(key, ())
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)


def _varied_columns(df: pd.DataFrame) -> frozenset[str]:
    return frozenset(str(column) for column in df.columns if _column_varies(df, str(column)))


def _column_varies(df: pd.DataFrame, column: str) -> bool:
    if column not in df.columns:
        return False
    try:
        return int(df[column].nunique(dropna=False)) > 1
    except TypeError:
        return False


def _column_has_missing(df: pd.DataFrame, column: str) -> bool:
    if column not in df.columns:
        return False
    try:
        return bool(df[column].isna().any())
    except (TypeError, ValueError):
        return False


def _first_numeric_varied(numeric_columns: Sequence[str], varied_columns: frozenset[str]) -> str | None:
    return next((str(column) for column in numeric_columns if str(column) in varied_columns), None) or (
        str(numeric_columns[0]) if numeric_columns else None
    )


def _first_existing(candidates: Sequence[str] | Any, available: Sequence[str]) -> str | None:
    available_set = {str(column) for column in available}
    return next((str(candidate) for candidate in candidates if str(candidate) in available_set), None)


def _first_existing_varied(
    candidates: Sequence[str],
    available: Sequence[str],
    varied_columns: frozenset[str],
) -> str | None:
    available_set = {str(column) for column in available}
    return next(
        (
            str(candidate)
            for candidate in candidates
            if str(candidate) in available_set and str(candidate) in varied_columns
        ),
        None,
    )


def _dedupe_existing(candidates: Sequence[str], available: Sequence[str]) -> tuple[str, ...]:
    available_set = {str(column) for column in available}
    result: list[str] = []
    for candidate in candidates:
        item = str(candidate)
        if item in available_set and item not in result:
            result.append(item)
    return tuple(result)


def _ensure_option(
    options: Sequence[str],
    preferred: str | None,
    *,
    none_first: bool = False,
) -> tuple[str, ...]:
    result: list[str] = []
    if none_first:
        result.append(_NONE_OPTION)
    for option in options:
        item = str(option)
        if item not in result:
            result.append(item)
    if preferred is not None and preferred not in result:
        insert_at = 1 if none_first and result and result[0] == _NONE_OPTION else 0
        result.insert(insert_at, preferred)
    return tuple(result)
