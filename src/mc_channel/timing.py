"""Shared timing estimates for active molecular transmitter channels.

These conservative estimates support workload planning and tail-duration
checks. They are not substitutes for the sampled transport response used by
the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

UM_TO_M = 1e-6


@dataclass(frozen=True)
class ActiveChannelTiming:
    """Transport and binding tail estimates for one active channel, in seconds."""

    channel: str
    distance_m: float
    diffusion_tail_s: float
    binding_tail_s: float

    @property
    def tail_s(self) -> float:
        return max(self.diffusion_tail_s, self.binding_tail_s)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _positive_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number.") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number.")
    return number


def _optional_positive_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def _pipeline(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    return _as_mapping(cfg.get("pipeline"))


def _binding(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    return _as_mapping(cfg.get("binding"))


def _binding_mode(cfg: Mapping[str, Any]) -> str:
    return str(_binding(cfg).get("mode", "reversible")).strip().lower()


def active_transmitter_channels(cfg: Mapping[str, Any]) -> tuple[str, ...]:
    """Return transmitter channels that can carry the selected modulation."""

    pipeline = _pipeline(cfg)
    modulation = str(pipeline.get("modulation", "Hybrid")).strip().upper()
    channel_profile = str(pipeline.get("channel_profile", "tri")).strip().lower()
    sero_active = channel_profile in {"dual", "tri"}

    if modulation == "MOSK":
        return ("DA", "SERO") if sero_active else ("DA",)
    if modulation.startswith("CSK"):
        target = str(pipeline.get("csk_target_channel", "DA")).strip().upper()
        if target == "SERO" and sero_active:
            return ("SERO",)
        return ("DA",)
    if modulation == "HYBRID":
        return ("DA", "SERO") if sero_active else ("DA",)
    return ("DA", "SERO") if sero_active else ("DA",)


def binding_tau_factor(cfg: Mapping[str, Any], default: float = 5.0) -> float:
    """Return the number of binding time constants included in a tail estimate."""

    pipeline = _pipeline(cfg)
    analysis = _as_mapping(cfg.get("analysis"))
    raw = analysis.get("binding_tau_factor", pipeline.get("binding_tau_factor", default))
    return _positive_float(default if raw is None else raw, "binding_tau_factor")


def channel_distance_m(
    cfg: Mapping[str, Any],
    channel: str,
    *,
    fallback_distance_um: float | None = None,
    channel_distances_m: Mapping[str, float] | None = None,
) -> float:
    """Resolve a channel distance in metres using documented config precedence."""

    if channel_distances_m is not None and channel in channel_distances_m:
        return _positive_float(channel_distances_m[channel], f"channel_distances_m.{channel}")

    pipeline = _pipeline(cfg)
    distances = _as_mapping(pipeline.get("channel_distances"))
    if channel in distances:
        return _positive_float(distances[channel], f"pipeline.channel_distances.{channel}") * UM_TO_M

    if fallback_distance_um is None:
        fallback_distance_um = _positive_float(pipeline.get("distance_um"), "pipeline.distance_um")
    return _positive_float(fallback_distance_um, "pipeline.distance_um") * UM_TO_M


def active_channel_timings(
    cfg: Mapping[str, Any],
    *,
    fallback_distance_um: float | None = None,
    channel_distances_m: Mapping[str, float] | None = None,
    include_binding: bool = True,
) -> tuple[ActiveChannelTiming, ...]:
    """Estimate tail durations for channels used by the selected modulation.

    The diffusion estimate is ``3 r^2 / D_eff``. For reversible binding, the
    binding estimate is ``binding_tau_factor / k_off``; explicit irreversible
    capture therefore has an unbounded binding tail.
    """

    nts = _as_mapping(cfg.get("neurotransmitters"))
    binding = _binding(cfg)
    factor = binding_tau_factor(cfg) if include_binding else 0.0
    timings: list[ActiveChannelTiming] = []

    for channel in active_transmitter_channels(cfg):
        nt = _as_mapping(nts.get(channel))
        d_m2_s = _positive_float(nt.get("D_m2_s"), f"neurotransmitters.{channel}.D_m2_s")
        lam = _positive_float(nt.get("lambda", 1.0), f"neurotransmitters.{channel}.lambda")
        distance_m = channel_distance_m(
            cfg,
            channel,
            fallback_distance_um=fallback_distance_um,
            channel_distances_m=channel_distances_m,
        )
        d_eff = d_m2_s / (lam**2)
        diffusion_tail_s = 3.0 * (distance_m**2) / max(d_eff, 1e-30)

        binding_tail_s = 0.0
        if include_binding:
            raw_k_off = nt.get("k_off_s", binding.get("k_off_s"))
            if raw_k_off is None:
                raw_k_off = binding.get("k_off_s")
            k_off = _optional_positive_float(raw_k_off)
            if k_off is not None:
                binding_tail_s = factor / max(k_off, 1e-12)
            else:
                try:
                    numeric_k_off = float(raw_k_off)
                except (TypeError, ValueError):
                    numeric_k_off = math.nan
                if (
                    _binding_mode(cfg) == "irreversible_capture"
                    and math.isfinite(numeric_k_off)
                    and numeric_k_off <= 0.0
                ):
                    binding_tail_s = math.inf

        timings.append(
            ActiveChannelTiming(
                channel=channel,
                distance_m=distance_m,
                diffusion_tail_s=float(diffusion_tail_s),
                binding_tail_s=float(binding_tail_s),
            )
        )
    return tuple(timings)


def worst_active_channel_tail_s(
    cfg: Mapping[str, Any],
    *,
    fallback_distance_um: float | None = None,
    channel_distances_m: Mapping[str, float] | None = None,
    include_binding: bool = True,
) -> float:
    """Return the longest estimated tail among active transmitter channels."""

    timings = active_channel_timings(
        cfg,
        fallback_distance_um=fallback_distance_um,
        channel_distances_m=channel_distances_m,
        include_binding=include_binding,
    )
    if not timings:
        return 0.0
    return max(timing.tail_s for timing in timings)
