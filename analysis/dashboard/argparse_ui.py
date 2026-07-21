"""Adapt runner ``argparse`` definitions into structured Streamlit controls.

The parser remains the source of truth for flags, defaults, and choices. This
adapter lets new runner options reach the dashboard without duplicating their CLI
contract, while explicit category metadata controls presentation only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Sequence

import streamlit as st


@dataclass(frozen=True)
class ParserOption:
    """Normalized view of one parser action for validation and rendering."""
    dest: str
    label: str
    help_text: str
    default: Any
    kind: str
    choices: tuple[str, ...]
    nargs: Any
    option_strings: tuple[str, ...]
    positive_flags: tuple[str, ...]
    negative_flags: tuple[str, ...]
    action: argparse.Action


@dataclass(frozen=True)
class ParserCategoryGroup:
    """Presentation-only grouping for parser destinations."""
    title: str
    dests: tuple[str, ...]
    description: str = ""


def _is_help_or_hidden(action: argparse.Action) -> bool:
    return not action.option_strings or action.help == argparse.SUPPRESS or isinstance(action, argparse._HelpAction)


def _is_bool_action(action: argparse.Action) -> bool:
    return isinstance(
        action,
        (
            argparse._StoreTrueAction,
            argparse._StoreFalseAction,
            argparse.BooleanOptionalAction,
        ),
    )


def _group_parser_actions(
    parser: argparse.ArgumentParser,
    exclude_dests: Iterable[str] = (),
) -> list[ParserOption]:
    grouped: dict[str, list[argparse.Action]] = {}
    excluded = set(exclude_dests)
    for action in parser._actions:
        if _is_help_or_hidden(action) or action.dest in excluded:
            continue
        grouped.setdefault(action.dest, []).append(action)

    options: list[ParserOption] = []
    for dest, actions in grouped.items():
        if all(_is_bool_action(action) for action in actions):
            option_strings = tuple(
                opt
                for action in actions
                for opt in action.option_strings
            )
            positive_flags: list[str] = []
            negative_flags: list[str] = []
            for action_item in actions:
                if isinstance(action_item, argparse.BooleanOptionalAction):
                    positive_flags.extend(opt for opt in action_item.option_strings if not opt.startswith("--no-"))
                    negative_flags.extend(opt for opt in action_item.option_strings if opt.startswith("--no-"))
                elif isinstance(action_item, argparse._StoreTrueAction):
                    positive_flags.extend(action_item.option_strings)
                elif isinstance(action_item, argparse._StoreFalseAction):
                    negative_flags.extend(action_item.option_strings)
            positive = tuple(positive_flags)
            negative = tuple(negative_flags)
            action = actions[-1]
            options.append(
                ParserOption(
                    dest=dest,
                    label=dest.replace("_", " "),
                    help_text=str(action.help or ""),
                    default=parser.get_default(dest),
                    kind="bool",
                    choices=(),
                    nargs=None,
                    option_strings=option_strings,
                    positive_flags=positive,
                    negative_flags=negative,
                    action=action,
                )
            )
            continue

        action = actions[-1]
        kind = "value"
        if isinstance(action, argparse._AppendAction):
            kind = "append"
        elif action.nargs in ("+", "*") or (isinstance(action.nargs, int) and int(action.nargs) > 1):
            kind = "multi"
        if action.choices:
            choices = tuple(str(choice) for choice in action.choices)
        else:
            choices = ()
        options.append(
            ParserOption(
                dest=dest,
                label=dest.replace("_", " "),
                help_text=str(action.help or ""),
                default=parser.get_default(dest),
                kind=kind,
                choices=choices,
                nargs=action.nargs,
                option_strings=tuple(action.option_strings),
                positive_flags=(),
                negative_flags=(),
                action=action,
            )
        )

    options.sort(key=lambda item: item.dest)
    return options


def _default_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(str(item) for item in value)
    return str(value)


def _multivalue_lines(raw: str) -> list[str]:
    items: list[str] = []
    for line in raw.splitlines():
        for token in line.split(","):
            clean = token.strip()
            if clean:
                items.append(clean)
    return items


def _numeric_kind(action: argparse.Action) -> str | None:
    action_type = getattr(action, "type", None)
    if action_type is int:
        return "int"
    if action_type is float:
        return "float"
    return None


NumericBounds = tuple[float | None, bool, float | None, bool]


def _numeric_bounds(
    option: ParserOption,
    numeric_bounds_overrides: Mapping[str, NumericBounds] | None = None,
) -> NumericBounds | None:
    kind = _numeric_kind(option.action)
    if kind is None:
        return None

    dest = option.dest.lower()
    if numeric_bounds_overrides and dest in numeric_bounds_overrides:
        return numeric_bounds_overrides[dest]

    flags = " ".join(option.option_strings).lower()
    help_text = option.help_text.lower()
    text = f"{dest} {flags} {help_text}"

    if dest == "decision_window_frac":
        return (0.1, False, 1.0, False)

    open_probability_dests = {
        "target_ser",
        "ser_target",
        "lod_screen_delta",
    }
    if dest in open_probability_dests:
        return (0.0, True, 1.0, True)

    inclusive_probability_dests = {
        "cal_eps_rel",
        "ctrl_rho_min_abs",
    }
    if dest in inclusive_probability_dests or dest.endswith("_prob") or "probability" in text:
        return (0.0, False, 1.0, False)

    if dest == "target_ci":
        return (0.0, False, 1.0, False)

    if dest == "guard_factor":
        return (-1.0, True, None, False)

    nonnegative_dests = {
        "anchor_seeds",
        "anchor_seq_len",
        "guard_max_ts",
        "guard_samples_cap",
        "isi_memory_cap",
        "lod_distance_warmup_count",
        "lod_distance_timeout_s",
        "max_symbol_duration_s",
        "max_ts_for_lod",
        "noise_only_seeds",
        "noise_only_seq_len",
        "point_workers",
        "seed_timeout_restarts",
        "seed_timeout_retries",
        "seed_workers",
        "ts_cap_s",
        "watchdog_secs",
        "nonlod_watchdog_secs",
    }
    if dest in nonnegative_dests or any(term in text for term in ("cap", "timeout", "duration")):
        return (0.0, False, None, False)

    positive_dests = {
        "cal_min_samples",
        "cal_min_seeds",
        "cal_patience",
        "distance_sweep_nm",
        "distance_um",
        "fixed_nm",
        "lod_distance_concurrency",
        "lod_max_nm",
        "lod_seq_len",
        "lod_validate_seq_len",
        "max_lod_validation_seeds",
        "max_workers",
        "mc",
        "min_ci_seeds",
        "min_decision_points",
        "nm",
        "parallel_modes",
        "samples",
        "seed_count",
        "seeds",
        "sequence_length",
        "ser_refine_points",
        "ts_parallel",
    }
    if dest in positive_dests:
        return (0.0, True, None, False)

    if kind == "int" and any(term in dest for term in ("workers", "seeds", "samples", "points", "concurrency")):
        return (0.0, True, None, False)

    return None


def _format_bound_error(label: str, value: float, bounds: tuple[float | None, bool, float | None, bool]) -> str | None:
    min_value, min_exclusive, max_value, max_exclusive = bounds
    if min_value is not None:
        too_small = value <= min_value if min_exclusive else value < min_value
        if too_small:
            comparator = "greater than" if min_exclusive else "at least"
            return f"{label} must be {comparator} {min_value:g}."
    if max_value is not None:
        too_large = value >= max_value if max_exclusive else value > max_value
        if too_large:
            comparator = "less than" if max_exclusive else "at most"
            return f"{label} must be {comparator} {max_value:g}."
    return None


def _validate_numeric_token(
    option: ParserOption,
    raw_value: str,
    *,
    numeric_bounds_overrides: Mapping[str, NumericBounds] | None = None,
) -> None:
    """Validate one numeric token against its parser action and UI bounds."""
    kind = _numeric_kind(option.action)
    if kind is None:
        return
    label = option.option_strings[0] if option.option_strings else option.dest
    try:
        value = int(raw_value) if kind == "int" else float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a valid {kind}.") from exc
    if not math.isfinite(float(value)):
        raise ValueError(f"{label} must be finite.")
    bounds = _numeric_bounds(option, numeric_bounds_overrides)
    if bounds is None:
        return
    message = _format_bound_error(label, float(value), bounds)
    if message:
        raise ValueError(message)


def validate_parser_tokens(
    parser: argparse.ArgumentParser,
    tokens: Sequence[str],
    *,
    scope_label: str = "Advanced controls",
    numeric_bounds_overrides: Mapping[str, NumericBounds] | None = None,
) -> None:
    """Validate structured and raw tokens against parser types and numeric bounds."""
    if not tokens:
        return
    options = _group_parser_actions(parser)
    option_by_flag = {flag: option for option in options for flag in option.option_strings}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        option = option_by_flag.get(token)
        inline_value: str | None = None
        if option is None and token.startswith("--") and "=" in token:
            flag, inline_value = token.split("=", 1)
            option = option_by_flag.get(flag)
        if option is None:
            index += 1
            continue
        if option.kind == "bool":
            index += 1
            continue

        value_tokens: list[str] = []
        if inline_value is not None:
            value_tokens = [inline_value]
            index += 1
        else:
            nargs = option.nargs
            if isinstance(nargs, int):
                value_tokens = list(tokens[index + 1 : index + 1 + int(nargs)])
                index += 1 + int(nargs)
            elif nargs in ("+", "*"):
                cursor = index + 1
                while cursor < len(tokens) and tokens[cursor] not in option_by_flag:
                    value_tokens.append(tokens[cursor])
                    cursor += 1
                index = cursor
            else:
                if index + 1 < len(tokens):
                    value_tokens = [tokens[index + 1]]
                index += 2

        for raw_value in value_tokens:
            try:
                _validate_numeric_token(
                    option,
                    raw_value,
                    numeric_bounds_overrides=numeric_bounds_overrides,
                )
            except ValueError as exc:
                raise ValueError(f"{scope_label}: {exc}") from exc


def _coerce_category_group(
    category: ParserCategoryGroup | Mapping[str, Any],
) -> ParserCategoryGroup:
    if isinstance(category, ParserCategoryGroup):
        return category
    if not isinstance(category, Mapping):
        raise TypeError("category_groups entries must be ParserCategoryGroup instances or mappings")

    title = str(category.get("title") or category.get("label") or "").strip()
    if not title:
        raise ValueError("category_groups entries require a non-empty 'title'")
    raw_dests = category.get("dests") or category.get("destinations") or ()
    dests = tuple(str(dest) for dest in raw_dests)
    return ParserCategoryGroup(
        title=title,
        dests=dests,
        description=str(category.get("description") or ""),
    )


def _build_category_sections(
    options: Sequence[ParserOption],
    category_groups: Sequence[ParserCategoryGroup | Mapping[str, Any]] | None,
    *,
    uncategorized_title: str,
    uncategorized_description: str | None,
) -> list[tuple[ParserCategoryGroup | None, list[ParserOption]]]:
    if not category_groups:
        return [(None, list(options))]

    option_map = {option.dest: option for option in options}
    assigned: set[str] = set()
    sections: list[tuple[ParserCategoryGroup | None, list[ParserOption]]] = []

    for raw_group in category_groups:
        group = _coerce_category_group(raw_group)
        grouped_options: list[ParserOption] = []
        for dest in group.dests:
            if dest in assigned:
                continue
            option = option_map.get(dest)
            if option is None:
                continue
            grouped_options.append(option)
            assigned.add(dest)
        if grouped_options:
            sections.append((group, grouped_options))

    remaining = [option for option in options if option.dest not in assigned]
    if remaining:
        fallback_title = uncategorized_title.strip() or "Other flags"
        sections.append(
            (
                ParserCategoryGroup(
                    title=fallback_title,
                    dests=tuple(option.dest for option in remaining),
                    description=uncategorized_description or "",
                ),
                remaining,
            )
        )
    return sections


def _render_option(
    option: ParserOption,
    *,
    key_prefix: str,
    tokens: list[str],
    raw_summary: list[str],
) -> None:
    widget_key = f"{key_prefix}_{option.dest}"
    label = f"`{option.option_strings[0]}`"
    help_text = option.help_text or None

    if option.kind == "bool":
        choices = ("Default", "Enable", "Disable") if option.negative_flags else ("Default", "Enable")
        state = st.selectbox(
            label,
            options=choices,
            key=widget_key,
            help=help_text,
        )
        if state == "Enable":
            flag = option.positive_flags[0] if option.positive_flags else ""
            if flag:
                tokens.append(flag)
                raw_summary.append(flag)
        elif state == "Disable":
            flag = option.negative_flags[0] if option.negative_flags else ""
            if flag:
                tokens.append(flag)
                raw_summary.append(flag)
        return

    if option.choices and option.kind == "value":
        choices = [f"Default ({option.default})", *option.choices]
        selected_value = st.selectbox(label, choices, key=widget_key, help=help_text)
        if not selected_value.startswith("Default"):
            tokens.extend([option.option_strings[0], selected_value])
            raw_summary.extend([option.option_strings[0], selected_value])
        return

    if option.choices and option.kind in {"append", "multi"}:
        selected_values = st.multiselect(
            label,
            options=list(option.choices),
            key=widget_key,
            help=help_text,
        )
        if selected_values:
            if option.kind == "append":
                for item in selected_values:
                    tokens.extend([option.option_strings[0], item])
                    raw_summary.extend([option.option_strings[0], item])
            else:
                tokens.append(option.option_strings[0])
                tokens.extend(selected_values)
                raw_summary.append(option.option_strings[0])
                raw_summary.extend(selected_values)
        return

    height = 96 if option.kind in {"append", "multi"} else None
    if option.kind in {"append", "multi"}:
        raw = st.text_area(
            label,
            key=widget_key,
            help=help_text,
            height=height,
            placeholder=_default_text(option.default),
        )
        items = _multivalue_lines(raw)
        if items:
            if option.kind == "append":
                for item in items:
                    tokens.extend([option.option_strings[0], item])
                    raw_summary.extend([option.option_strings[0], item])
            else:
                tokens.append(option.option_strings[0])
                tokens.extend(items)
                raw_summary.append(option.option_strings[0])
                raw_summary.extend(items)
        return

    raw_value = st.text_input(
        label,
        key=widget_key,
        help=help_text,
        placeholder=_default_text(option.default),
    ).strip()
    if raw_value:
        tokens.extend([option.option_strings[0], raw_value])
        raw_summary.extend([option.option_strings[0], raw_value])


def render_parser_section(
    parser: argparse.ArgumentParser,
    *,
    title: str,
    key_prefix: str,
    exclude_dests: Iterable[str] = (),
    description: str | None = None,
    category_groups: Sequence[ParserCategoryGroup | Mapping[str, Any]] | None = None,
    uncategorized_title: str = "Other flags",
    uncategorized_description: str | None = None,
    show_raw_extra: bool = True,
    raw_extra_label: str = "Raw extra CLI",
    raw_extra_help: str = "Optional raw flags appended after the structured controls in this section.",
) -> tuple[list[str], str]:
    """Render parser actions and return validated CLI tokens plus a readable summary."""
    options = _group_parser_actions(parser, exclude_dests=exclude_dests)
    tokens: list[str] = []
    raw_summary: list[str] = []
    sections = _build_category_sections(
        options,
        category_groups,
        uncategorized_title=uncategorized_title,
        uncategorized_description=uncategorized_description,
    )
    with st.expander(title, expanded=False):
        if description:
            st.caption(description)
        for index, (group, group_options) in enumerate(sections):
            if group is None:
                for option in group_options:
                    _render_option(option, key_prefix=key_prefix, tokens=tokens, raw_summary=raw_summary)
                continue

            with st.container(border=True):
                st.markdown(f"##### {group.title}")
                if group.description:
                    st.caption(group.description)
                for option in group_options:
                    grouped_key_prefix = f"{key_prefix}_group_{index}"
                    _render_option(
                        option,
                        key_prefix=grouped_key_prefix,
                        tokens=tokens,
                        raw_summary=raw_summary,
                    )

        raw_extra = ""
        if show_raw_extra:
            raw_extra = st.text_area(
                raw_extra_label,
                key=f"{key_prefix}_raw",
                help=raw_extra_help,
                height=70,
            ).strip()
            if raw_extra:
                raw_summary.append(raw_extra)

    return tokens, raw_extra
