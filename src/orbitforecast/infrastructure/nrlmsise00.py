"""Thread-serialized ctypes boundary for the project NRLMSISE-00 C kernel."""

from __future__ import annotations

import copy
import ctypes as ct
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import math
from numbers import Integral, Real
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from orbitforecast.infrastructure.atmosphere_inputs import AtmosphereInputs
from orbitforecast.infrastructure.space_weather import SpaceWeatherError, parse_utc_timestamp


class Nrlmsise00Error(ValueError):
    """Raised before invalid values can reach the native C ABI."""


class _ApArray(ct.Structure):
    _fields_ = [("a", ct.c_double * 7)]


class _Input(ct.Structure):
    _fields_ = [("year", ct.c_int), ("doy", ct.c_int), ("sec", ct.c_double), ("alt", ct.c_double), ("g_lat", ct.c_double), ("g_long", ct.c_double), ("lst", ct.c_double), ("f107A", ct.c_double), ("f107", ct.c_double), ("ap", ct.c_double), ("ap_a", ct.POINTER(_ApArray))]


class _Flags(ct.Structure):
    _fields_ = [("switches", ct.c_int * 24), ("sw", ct.c_double * 24), ("swc", ct.c_double * 24)]


class _Output(ct.Structure):
    _fields_ = [("d", ct.c_double * 9), ("t", ct.c_double * 2)]


_LOCK = RLock()
_LIBRARY: tuple[Any, Any, Any, Path] | None = None
_APPROXIMATION = "utc_mean_solar_time_approximation"


@dataclass(frozen=True)
class DensityResult:
    density_kg_m3: float
    kernel: str
    inputs: Mapping[str, object]
    driver_provenance: Mapping[str, object] | None = None

    def as_dict(self) -> dict[str, object]:
        return copy.deepcopy({"density_kg_m3": self.density_kg_m3, "kernel": self.kernel, "inputs": dict(self.inputs), "driver_provenance": dict(self.driver_provenance) if self.driver_provenance is not None else None})


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _native() -> tuple[Any, Any, Any, Path]:
    global _LIBRARY
    if _LIBRARY is None:
        root = Path(__file__).resolve().parents[3]
        path = root / ".conda" / "orbitforecast" / "Library" / "bin" / "nrlmsise00.dll"
        if not path.is_file():
            raise Nrlmsise00Error("project-environment nrlmsise00.dll is unavailable")
        library = ct.CDLL(str(path))
        gtd7, gtd7d = library.gtd7, library.gtd7d
        for function in (gtd7, gtd7d):
            function.argtypes = [ct.POINTER(_Input), ct.POINTER(_Flags), ct.POINTER(_Output)]
            function.restype = None
        _LIBRARY = (gtd7, gtd7d, library, path)
    return _LIBRARY


def _real(name: str, value: object, *, lower: float | None = None, upper: float | None = None, lower_inclusive: bool = True) -> float:
    if isinstance(value, bool) or isinstance(value, str) or not isinstance(value, Real):
        raise Nrlmsise00Error(f"{name} must be a finite real scalar")
    number = float(value)
    if not math.isfinite(number) or (lower is not None and (number < lower if lower_inclusive else number <= lower)) or (upper is not None and number > upper):
        raise Nrlmsise00Error(f"{name} is outside the supported finite range")
    return number


def _calendar(year: object, doy: object, seconds_of_day: object) -> tuple[int, int, float]:
    if isinstance(year, bool) or isinstance(doy, bool) or not isinstance(year, Integral) or not isinstance(doy, Integral):
        raise Nrlmsise00Error("year and doy must be integer calendar values")
    year, doy = int(year), int(doy)
    try:
        day = date.fromordinal(date(year, 1, 1).toordinal() + doy - 1)
    except ValueError as error:
        raise Nrlmsise00Error("year/doy is not a valid calendar day") from error
    if day.year != year:
        raise Nrlmsise00Error("year/doy is not a valid calendar day")
    seconds = _real("seconds_of_day", seconds_of_day, lower=0.0)
    if seconds >= 86400.0:
        raise Nrlmsise00Error("seconds_of_day is outside the supported finite range")
    return year, doy, seconds


def _history(ap_mode: object, ap_daily: object, ap_history: object) -> tuple[str, float, tuple[float, ...] | None]:
    if ap_mode not in {"daily", "storm"}:
        raise Nrlmsise00Error("ap_mode must be explicitly daily or storm")
    daily = _real("ap_daily", ap_daily, lower=0.0)
    if ap_mode == "daily":
        if ap_history is not None:
            raise Nrlmsise00Error("daily mode must not provide an Ap history")
        return "daily", daily, None
    if isinstance(ap_history, (str, bytes)) or not isinstance(ap_history, Sequence) or len(ap_history) != 7:
        raise Nrlmsise00Error("storm mode requires exactly seven Ap values")
    return "storm", daily, tuple(_real(f"ap_history[{index}]", value, lower=0.0) for index, value in enumerate(ap_history))


def evaluate_density(*, year: int, doy: int, seconds_of_day: float, altitude_m: float, geodetic_latitude_rad: float, longitude_rad: float, local_solar_time_hours: float, f107_daily: float, f107_average: float, ap_mode: str, ap_daily: float, ap_history: Sequence[float] | None, include_anomalous_oxygen: bool) -> DensityResult:
    """Evaluate one explicit low-level NRLMSISE point in SI units."""
    year, doy, seconds_of_day = _calendar(year, doy, seconds_of_day)
    altitude_m = _real("altitude_m", altitude_m, lower=80000.0, upper=1000000.0)
    latitude = _real("geodetic_latitude_rad", geodetic_latitude_rad, lower=-math.pi / 2, upper=math.pi / 2)
    longitude = _real("longitude_rad", longitude_rad, lower=-math.pi, upper=math.pi)
    lst = _real("local_solar_time_hours", local_solar_time_hours, lower=0.0)
    if lst >= 24.0:
        raise Nrlmsise00Error("local_solar_time_hours is outside the supported finite range")
    f107_daily, f107_average = _real("f107_daily", f107_daily, lower=0.0, lower_inclusive=False), _real("f107_average", f107_average, lower=0.0, lower_inclusive=False)
    mode, ap_daily, history = _history(ap_mode, ap_daily, ap_history)
    if not isinstance(include_anomalous_oxygen, bool):
        raise Nrlmsise00Error("include_anomalous_oxygen must be boolean")
    ap_array = _ApArray((ct.c_double * 7)(*(history or (0.0,) * 7)))
    flags = _Flags(); flags.switches[0] = 1
    for index in range(1, 24): flags.switches[index] = 1
    flags.switches[9] = -1 if mode == "storm" else 1
    raw = _Input(year, doy, seconds_of_day, altitude_m / 1000.0, math.degrees(latitude), math.degrees(longitude), lst, f107_average, f107_daily, ap_daily, ct.pointer(ap_array))
    native, anomalous, _, library_path = _native()
    output = _Output()
    with _LOCK:
        (anomalous if include_anomalous_oxygen else native)(ct.byref(raw), ct.byref(flags), ct.byref(output))
    density = float(output.d[5])
    if not math.isfinite(density) or density <= 0:
        raise Nrlmsise00Error("native density is not finite and positive")
    header_path = library_path.parents[1] / "include" / "nrlmsise00" / "nrlmsise-00.h"
    inputs = {"year": year, "doy": doy, "seconds_of_day": seconds_of_day, "altitude_m": altitude_m, "geodetic_latitude_rad": latitude, "longitude_rad": longitude, "local_solar_time_hours": lst, "f107_daily": f107_daily, "f107_average": f107_average, "ap_mode": mode, "ap_daily": ap_daily, "ap_history": list(history) if history else None, "include_anomalous_oxygen": include_anomalous_oxygen, "switches": {str(index): int(flags.switches[index]) for index in range(24)}, "dll_sha256": _sha256(library_path), "header_sha256": _sha256(header_path) if header_path.is_file() else None}
    return DensityResult(density, "gtd7d" if include_anomalous_oxygen else "gtd7", MappingProxyType(inputs))


def evaluate_atmosphere_inputs(inputs: AtmosphereInputs, *, altitude_m: float, geodetic_latitude_rad: float, longitude_rad: float, local_time_approximation: str, include_anomalous_oxygen: bool) -> DensityResult:
    """Map audited TASK-017 drivers to one C-kernel point without re-querying weather."""
    if not isinstance(inputs, AtmosphereInputs):
        raise Nrlmsise00Error("inputs must be an AtmosphereInputs instance")
    if local_time_approximation != _APPROXIMATION:
        raise Nrlmsise00Error(f"local_time_approximation must be {_APPROXIMATION}")
    try:
        parse_utc_timestamp(inputs.utc_timestamp, label="AtmosphereInputs.utc_timestamp")
    except SpaceWeatherError as error:
        raise Nrlmsise00Error("AtmosphereInputs.utc_timestamp is not a strict UTC timestamp") from error
    second_text = inputs.utc_timestamp[17:]
    if second_text.endswith("Z"):
        second_text = second_text[:-1]
    elif second_text.endswith("+00:00"):
        second_text = second_text[:-6]
    else:
        raise Nrlmsise00Error("AtmosphereInputs UTC timestamp must carry a UTC offset")
    if second_text.split(".", 1)[0] == "60":
        raise Nrlmsise00Error("density convenience input rejects leap seconds; do not collapse the UTC calendar")
    # The strict parser above validates the original UTC spelling.  Do not use
    # ``Time.isot`` here: its default display precision can round 23:59:59.9999
    # into the next calendar date.
    day = date.fromisoformat(inputs.utc_timestamp[:10])
    if inputs.utc_date != day.isoformat():
        raise Nrlmsise00Error("AtmosphereInputs utc_date disagrees with its strict UTC timestamp")
    hour, minute, second = int(inputs.utc_timestamp[11:13]), int(inputs.utc_timestamp[14:16]), float(second_text)
    expected_slot = hour // 3
    if isinstance(inputs.ap_slot, bool) or not isinstance(inputs.ap_slot, Integral) or int(inputs.ap_slot) != expected_slot:
        raise Nrlmsise00Error("AtmosphereInputs ap_slot disagrees with its strict UTC timestamp")
    seconds = hour * 3600.0 + minute * 60.0 + second
    local = (seconds / 3600.0 + math.degrees(_real("longitude_rad", longitude_rad, lower=-math.pi, upper=math.pi)) / 15.0) % 24.0
    result = evaluate_density(year=day.year, doy=day.timetuple().tm_yday, seconds_of_day=seconds, altitude_m=altitude_m, geodetic_latitude_rad=geodetic_latitude_rad, longitude_rad=longitude_rad, local_solar_time_hours=local, f107_daily=inputs.f107_daily, f107_average=inputs.f107_average, ap_mode=inputs.ap_mode, ap_daily=inputs.ap_daily, ap_history=inputs.ap_history, include_anomalous_oxygen=include_anomalous_oxygen)
    return DensityResult(result.density_kg_m3, result.kernel, result.inputs, MappingProxyType(copy.deepcopy(inputs.as_dict())))
