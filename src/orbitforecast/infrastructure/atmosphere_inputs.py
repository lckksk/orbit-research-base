"""Auditable NRLMSISE-00 space-weather input construction, without density.

The module maps already-validated offline space-weather snapshots into the
flux and Ap quantities specified by the NRLMSISE input interface.  It does not
load a density backend, create a position-dependent atmosphere, or compute drag.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from orbitforecast.infrastructure.space_weather import (
    SpaceWeatherError,
    SpaceWeatherQueryResult,
    SpaceWeatherSnapshot,
    parse_utc_timestamp,
    query_causal,
    query_retrospective,
)


class AtmosphereInputError(ValueError):
    """Raised when a required model-driver value is missing or invalid."""


@dataclass(frozen=True)
class SourceContribution:
    """One raw source value and the output element it supports."""

    output: str
    result: SpaceWeatherQueryResult
    slot_offset: int | None = None

    def as_dict(self) -> dict[str, object]:
        value = {"output": self.output, "source": self.result.as_dict()}
        if self.slot_offset is not None:
            value["slot_offset"] = self.slot_offset
        return value


@dataclass(frozen=True)
class AtmosphereInputs:
    """Immutable, source-complete inputs for a future density-backend task."""

    utc_timestamp: str
    utc_date: str
    ap_slot: int  # zero-based: 0=[00,03), ..., 7=[21,next day 00)
    ap_mode: str
    as_of: str | None
    flux_average_strategy: str
    f107_daily: float
    f107_average: float
    ap_daily: float
    ap_history: tuple[float, ...] | None
    units: Mapping[str, str]
    synthetic: bool
    not_for_causal_input: bool
    is_standard_center81_input: bool
    sources: tuple[SourceContribution, ...]

    def as_dict(self) -> dict[str, object]:
        """Return a fresh deep-exportable structure without sharing internals."""
        return {
            "utc_timestamp": self.utc_timestamp,
            "utc_date": self.utc_date,
            "ap_slot": self.ap_slot,
            "ap_slot_indexing": "zero-based; 0=[00:00,03:00), ..., 7=[21:00,next day 00:00)",
            "ap_mode": self.ap_mode,
            "as_of": self.as_of,
            "flux_columns": {"daily": "F10.7_OBS", "average_strategy": self.flux_average_strategy},
            "f107_daily": self.f107_daily,
            "f107_average": self.f107_average,
            "ap_daily": self.ap_daily,
            "ap_history": list(self.ap_history) if self.ap_history is not None else None,
            "units": dict(self.units),
            "synthetic": self.synthetic,
            "not_for_causal_input": self.not_for_causal_input,
            "is_standard_center81_input": self.is_standard_center81_input,
            "sources": [source.as_dict() for source in self.sources],
        }


def _validate_mode(ap_mode: object) -> str:
    if ap_mode not in {"daily", "storm"}:
        raise AtmosphereInputError("ap_mode must be explicitly daily or storm")
    return str(ap_mode)


def _validate_snapshot(snapshot: object) -> SpaceWeatherSnapshot:
    if not isinstance(snapshot, SpaceWeatherSnapshot):
        raise AtmosphereInputError("snapshot must be a SpaceWeatherSnapshot loaded by space_weather")
    return snapshot


def _validate_snapshots(snapshots: object) -> tuple[SpaceWeatherSnapshot, ...]:
    if isinstance(snapshots, (str, bytes)):
        raise AtmosphereInputError("snapshots must be a non-empty collection of SpaceWeatherSnapshot")
    try:
        values = tuple(snapshots)  # type: ignore[arg-type]
    except TypeError as error:
        raise AtmosphereInputError("snapshots must be a non-empty collection of SpaceWeatherSnapshot") from error
    if not values:
        raise AtmosphereInputError("snapshots must be non-empty")
    return tuple(_validate_snapshot(item) for item in values)


def _reusable_allowed_flux_types(allowed_flux_types: Iterable[str]) -> Iterable[str]:
    """Materialize a valid one-shot iterable once before repeated causal queries.

    Validation deliberately remains in ``space_weather.query_causal`` so this
    boundary retains its public rejection behavior for strings, empty values,
    and invalid iterables or members.
    """
    if isinstance(allowed_flux_types, (str, bytes)):
        return allowed_flux_types
    try:
        return tuple(allowed_flux_types)
    except TypeError:
        return allowed_flux_types


def _utc_calendar(timestamp: object) -> tuple[str, date, int]:
    """Validate through the shared public parser, then apply UTC calendar bins."""
    parse_utc_timestamp(timestamp, label="utc_timestamp")
    assert isinstance(timestamp, str)  # established by parse_utc_timestamp
    calendar = date.fromisoformat(timestamp[:10])
    slot = int(timestamp[11:13]) // 3
    return timestamp, calendar, slot


def _previous_day(value: date) -> str:
    return (value - timedelta(days=1)).isoformat()


def _slot_reference(target: date, current_slot: int, offset: int) -> tuple[str, int]:
    """Return calendar day and zero-based three-hour slot for a history offset."""
    absolute_slot = current_slot - offset
    day_shift, slot = divmod(absolute_slot, 8)
    return (target + timedelta(days=day_shift)).isoformat(), slot


def _required_value(result: SpaceWeatherQueryResult, *, label: str, positive: bool) -> float:
    if result.value is None:
        raise AtmosphereInputError(f"{label} is missing")
    value = float(result.value)
    if positive and value <= 0:
        raise AtmosphereInputError(f"{label} must be positive")
    return value


def _build_result(
    *,
    timestamp: str,
    target: date,
    slot: int,
    ap_mode: str,
    as_of: str | None,
    average_strategy: str,
    daily_flux: SpaceWeatherQueryResult,
    average_flux: SpaceWeatherQueryResult,
    daily_ap: SpaceWeatherQueryResult,
    storm_values: list[tuple[int, SpaceWeatherQueryResult]] | None,
    not_for_causal_input: bool,
    is_standard_center81_input: bool,
) -> AtmosphereInputs:
    f107_daily = _required_value(daily_flux, label="F10.7_OBS D-1", positive=True)
    f107_average = _required_value(average_flux, label=f"F10.7_OBS {average_strategy}", positive=True)
    ap_daily = _required_value(daily_ap, label="AP_AVG D", positive=False)
    sources: list[SourceContribution] = [
        SourceContribution("f107_daily", daily_flux),
        SourceContribution("f107_average", average_flux),
        SourceContribution("ap_daily", daily_ap),
    ]
    history: tuple[float, ...] | None = None
    if ap_mode == "storm":
        assert storm_values is not None
        raw: dict[int, tuple[float, SpaceWeatherQueryResult]] = {}
        for offset, source in storm_values:
            raw[offset] = (_required_value(source, label=f"storm Ap slot offset {offset}", positive=False), source)
        values = [ap_daily, raw[0][0], raw[1][0], raw[2][0], raw[3][0]]
        values.append(sum(raw[index][0] for index in range(4, 12)) / 8.0)
        values.append(sum(raw[index][0] for index in range(12, 20)) / 8.0)
        history = tuple(values)
        sources.append(SourceContribution("ap_history[0]", daily_ap))
        for offset in range(20):
            output = f"ap_history[{offset + 1}]" if offset < 4 else ("ap_history[5]" if offset < 12 else "ap_history[6]")
            sources.append(SourceContribution(output, raw[offset][1], slot_offset=offset))
    return AtmosphereInputs(
        utc_timestamp=timestamp,
        utc_date=target.isoformat(),
        ap_slot=slot,
        ap_mode=ap_mode,
        as_of=as_of,
        flux_average_strategy=average_strategy,
        f107_daily=f107_daily,
        f107_average=f107_average,
        ap_daily=ap_daily,
        ap_history=history,
        units=MappingProxyType({"f107": "sfu", "ap": "Ap source index"}),
        synthetic=any(source.result.synthetic for source in sources),
        not_for_causal_input=not_for_causal_input,
        is_standard_center81_input=is_standard_center81_input,
        sources=tuple(sources),
    )


def build_retrospective_atmosphere_inputs(
    snapshot: SpaceWeatherSnapshot,
    *,
    utc_timestamp: str,
    ap_mode: str,
) -> AtmosphereInputs:
    """Build standard CENTER81 inputs from one retrospective snapshot."""
    snapshot = _validate_snapshot(snapshot)
    ap_mode = _validate_mode(ap_mode)
    timestamp, target, slot = _utc_calendar(utc_timestamp)
    daily_flux = query_retrospective(snapshot, date=_previous_day(target), field="F10.7_OBS")
    average_flux = query_retrospective(snapshot, date=target.isoformat(), field="F10.7_OBS_CENTER81")
    daily_ap = query_retrospective(snapshot, date=target.isoformat(), field="AP_AVG")
    storm_values = None
    if ap_mode == "storm":
        storm_values = []
        for offset in range(20):
            source_date, source_slot = _slot_reference(target, slot, offset)
            storm_values.append((offset, query_retrospective(snapshot, date=source_date, field=f"AP{source_slot + 1}")))
    return _build_result(
        timestamp=timestamp,
        target=target,
        slot=slot,
        ap_mode=ap_mode,
        as_of=None,
        average_strategy="center81",
        daily_flux=daily_flux,
        average_flux=average_flux,
        daily_ap=daily_ap,
        storm_values=storm_values,
        not_for_causal_input=True,
        is_standard_center81_input=True,
    )


def build_causal_atmosphere_inputs(
    snapshots: Sequence[SpaceWeatherSnapshot],
    *,
    utc_timestamp: str,
    as_of: str,
    allowed_flux_types: Iterable[str],
    ap_mode: str,
    average_strategy: str,
) -> AtmosphereInputs:
    """Build LAST81-approximation inputs using only snapshots available at as_of."""
    snapshots = _validate_snapshots(snapshots)
    ap_mode = _validate_mode(ap_mode)
    if average_strategy != "last81_approximation":
        raise AtmosphereInputError("causal average_strategy must be explicit last81_approximation")
    timestamp, target, slot = _utc_calendar(utc_timestamp)
    parse_utc_timestamp(as_of, label="as_of")
    allowed_flux_types = _reusable_allowed_flux_types(allowed_flux_types)
    daily_flux = query_causal(snapshots, date=_previous_day(target), field="F10.7_OBS", as_of=as_of, allowed_flux_types=allowed_flux_types)
    average_flux = query_causal(snapshots, date=target.isoformat(), field="F10.7_OBS_LAST81", as_of=as_of, allowed_flux_types=allowed_flux_types)
    daily_ap = query_causal(snapshots, date=target.isoformat(), field="AP_AVG", as_of=as_of, allowed_flux_types=allowed_flux_types)
    storm_values = None
    if ap_mode == "storm":
        storm_values = []
        for offset in range(20):
            source_date, source_slot = _slot_reference(target, slot, offset)
            storm_values.append((offset, query_causal(snapshots, date=source_date, field=f"AP{source_slot + 1}", as_of=as_of, allowed_flux_types=allowed_flux_types)))
    return _build_result(
        timestamp=timestamp,
        target=target,
        slot=slot,
        ap_mode=ap_mode,
        as_of=as_of,
        average_strategy=average_strategy,
        daily_flux=daily_flux,
        average_flux=average_flux,
        daily_ap=daily_ap,
        storm_values=storm_values,
        not_for_causal_input=False,
        is_standard_center81_input=False,
    )
