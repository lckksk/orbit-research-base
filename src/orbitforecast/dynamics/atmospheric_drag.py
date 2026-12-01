"""Pinned GCRS-to-drag boundary for a no-wind, co-rotating atmosphere.

This module intentionally stops at a point acceleration.  It does not create a
propagator, look up weather, or infer a time from a state.  Callers supply the
audited :class:`~orbitforecast.infrastructure.atmosphere_inputs.AtmosphereInputs`
object and its UTC timestamp remains the only atmospheric epoch.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from numbers import Real
from types import MappingProxyType
from typing import Mapping

import numpy as np
from astropy import units as u
from astropy.coordinates import EarthLocation

from orbitforecast.infrastructure.atmosphere_inputs import AtmosphereInputs
from orbitforecast.infrastructure.nrlmsise00 import DensityResult, Nrlmsise00Error, evaluate_atmosphere_inputs
from orbitforecast.infrastructure.numeric_validation import reject_boolean_input
from orbitforecast.infrastructure.space_weather import SpaceWeatherError, parse_utc_timestamp
from orbitforecast.infrastructure.time_frames import TimeFrames


class AtmosphericDragError(ValueError):
    """Raised when a point-drag input cannot be interpreted safely in SI."""


def _real(value: object, name: str, *, positive: bool = False) -> float:
    try:
        reject_boolean_input(value, name)
    except ValueError as error:
        raise AtmosphericDragError(str(error)) from error
    if hasattr(value, "unit") or isinstance(value, (str, bytes)) or not isinstance(value, Real):
        raise AtmosphericDragError(f"{name} must be a unitless real SI scalar")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0) or (not positive and result < 0.0):
        qualifier = "positive" if positive else "nonnegative"
        raise AtmosphericDragError(f"{name} must be finite and {qualifier}")
    return result


def _vector_si(value: object, name: str) -> np.ndarray:
    """Validate a single finite 3-vector before a float conversion can coerce bool."""
    try:
        reject_boolean_input(value, name)
    except ValueError as error:
        raise AtmosphericDragError(str(error)) from error
    if isinstance(value, (str, bytes)):
        raise AtmosphericDragError(f"{name} must be a finite 3-vector")
    raw = np.asarray(value, dtype=object)
    if raw.shape != (3,):
        raise AtmosphericDragError(f"{name} must have shape (3,)")
    for item in raw:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, Real):
            raise AtmosphericDragError(f"{name} must contain real non-boolean values")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise AtmosphericDragError(f"{name} must be finite")
    return result


def drag_acceleration_si(
    density_kg_m3: object,
    drag_coefficient: object,
    area_m2: object,
    mass_kg: object,
    relative_velocity_m_s: object,
) -> np.ndarray:
    """Return ``-rho*Cd*A/(2m)*|v|*v`` in m/s² for an SI 3-vector.

    Zero density, coefficient, area, or speed returns an exact IEEE zero
    vector after all inputs have been validated.  Finite products are scaled
    per component so avoidable intermediate overflow does not change a
    representable result.  This low-level function has no frame semantics;
    its velocity must already be the spacecraft velocity relative to the
    atmosphere in one frame.
    """
    rho = _real(density_kg_m3, "density_kg_m3")
    cd = _real(drag_coefficient, "drag_coefficient")
    area = _real(area_m2, "area_m2")
    mass = _real(mass_kg, "mass_kg", positive=True)
    velocity = _vector_si(relative_velocity_m_s, "relative_velocity_m_s")
    # DEFECT-019-004: zero coefficients take precedence over a norm that
    # would overflow for otherwise valid finite velocity components.
    if rho == 0.0 or cd == 0.0 or area == 0.0:
        return np.zeros(3, dtype=np.float64)
    speed = math.hypot(*map(float, velocity))
    if not math.isfinite(speed):
        raise AtmosphericDragError("relative_velocity_m_s norm is not finite")
    if speed == 0.0:
        return np.zeros(3, dtype=np.float64)
    result = np.zeros(3, dtype=np.float64)
    for index, component in enumerate(velocity):
        if component == 0.0:
            continue
        # frexp/ldexp keeps the numerator and denominator normalized until
        # their combined exponent is known.  In particular, rho=mass=1e308
        # remains the representable analytic result instead of overflowing
        # first at ``2.0 * mass``.
        mantissa = 1.0
        exponent = 0
        for value in (rho, cd, area, speed, abs(float(component))):
            fraction, power = math.frexp(value)
            mantissa *= fraction
            exponent += power
        mass_fraction, mass_power = math.frexp(mass)
        mantissa /= 2.0 * mass_fraction
        exponent -= mass_power
        try:
            magnitude = math.ldexp(mantissa, exponent)
        except OverflowError as error:
            raise AtmosphericDragError("drag calculation overflowed or produced a non-finite acceleration") from error
        if not math.isfinite(magnitude):
            raise AtmosphericDragError("drag calculation overflowed or produced a non-finite acceleration")
        result[index] = -math.copysign(magnitude, float(component))
    return result


def _quantity_vector(value: object, unit: u.UnitBase, name: str) -> u.Quantity:
    if not isinstance(value, u.Quantity):
        raise AtmosphericDragError(f"{name} requires an explicit Astropy Quantity")
    try:
        converted = value.to(unit)
    except u.UnitConversionError as error:
        raise AtmosphericDragError(f"{name} must have units convertible to {unit}") from error
    numbers = _vector_si(converted.value, name)
    return numbers * unit


@dataclass(frozen=True)
class AtmosphericDragResult:
    """Immutable point result; ``as_dict`` always returns fresh nested values."""

    epoch_utc: str
    gcrs_position_m: np.ndarray
    gcrs_velocity_m_s: np.ndarray
    itrs_position_m: np.ndarray
    itrs_velocity_m_s: np.ndarray
    geodetic_latitude_rad: float
    longitude_rad: float
    ellipsoid_height_m: float
    relative_velocity_itrs_m_s: np.ndarray
    relative_velocity_gcrs_m_s: np.ndarray
    acceleration_itrs_m_s2: np.ndarray
    acceleration_gcrs_m_s2: np.ndarray
    density: DensityResult
    driver_provenance: Mapping[str, object]
    eop_quality: Mapping[str, object]
    parameters: Mapping[str, float]

    def as_dict(self) -> dict[str, object]:
        # DensityResult and provenance hold nested mappings.  A one-level dict
        # copy would expose their child objects to callers of this boundary.
        # Keep every export detached from the stored audit record.
        density = deepcopy(self.density.as_dict())
        driver_provenance = deepcopy(dict(self.driver_provenance))
        return {
            "epoch_utc": self.epoch_utc,
            "gcrs": {"position_m": self.gcrs_position_m.tolist(), "velocity_m_s": self.gcrs_velocity_m_s.tolist()},
            "itrs": {"position_m": self.itrs_position_m.tolist(), "velocity_m_s": self.itrs_velocity_m_s.tolist()},
            "geodetic_wgs84": {
                "latitude_rad": self.geodetic_latitude_rad,
                "longitude_rad": self.longitude_rad,
                "ellipsoid_height_m": self.ellipsoid_height_m,
                "a_m": 6378137.0,
                "flattening": 1.0 / 298.257223563,
            },
            "relative_velocity": {
                "itrs_m_s": self.relative_velocity_itrs_m_s.tolist(),
                "gcrs_m_s": self.relative_velocity_gcrs_m_s.tolist(),
                "atmosphere": "no wind; rigid co-rotation; stationary in ITRS",
            },
            "acceleration": {"itrs_m_s2": self.acceleration_itrs_m_s2.tolist(), "gcrs_m_s2": self.acceleration_gcrs_m_s2.tolist()},
            "density": density,
            "driver_provenance": driver_provenance,
            "eop_quality": deepcopy(dict(self.eop_quality)),
            "parameters": deepcopy(dict(self.parameters)),
        }


class AtmosphericDrag:
    """Evaluate a single GCRS point against a fixed-EOP co-rotating atmosphere."""

    def __init__(self, *, frames: TimeFrames | None = None) -> None:
        self.frames = frames if frames is not None else TimeFrames(allow_prediction=False)
        if not isinstance(self.frames, TimeFrames):
            raise AtmosphericDragError("frames must be a TimeFrames instance")

    def evaluate(
        self,
        gcrs_position: u.Quantity,
        gcrs_velocity: u.Quantity,
        inputs: AtmosphereInputs,
        *,
        drag_coefficient: object,
        area_m2: object,
        mass_kg: object,
        local_time_approximation: str,
        include_anomalous_oxygen: bool,
    ) -> AtmosphericDragResult:
        position = _quantity_vector(gcrs_position, u.m, "gcrs_position")
        velocity = _quantity_vector(gcrs_velocity, u.m / u.s, "gcrs_velocity")
        cd = _real(drag_coefficient, "drag_coefficient")
        area = _real(area_m2, "area_m2")
        mass = _real(mass_kg, "mass_kg", positive=True)
        if not isinstance(inputs, AtmosphereInputs):
            raise AtmosphericDragError("inputs must be an AtmosphereInputs instance")
        if not isinstance(include_anomalous_oxygen, bool):
            raise AtmosphericDragError("include_anomalous_oxygen must be boolean")
        try:
            epoch = parse_utc_timestamp(inputs.utc_timestamp, label="AtmosphereInputs.utc_timestamp")
        except SpaceWeatherError as error:
            raise AtmosphericDragError("AtmosphereInputs.utc_timestamp is not a strict UTC timestamp") from error
        if not epoch.isscalar:
            raise AtmosphericDragError("AtmosphereInputs.utc_timestamp must be scalar")
        eop_quality = self.frames.check_eop(epoch)
        itrs_position, itrs_velocity = self.frames.transform(
            position, velocity, epoch, source="GCRS", target="ITRS"
        )
        location = EarthLocation.from_geocentric(*itrs_position)
        geodetic = location.to_geodetic(ellipsoid="WGS84")
        latitude = float(geodetic.lat.to_value(u.rad))
        longitude = float(geodetic.lon.wrap_at(180.0 * u.deg).to_value(u.rad))
        height = float(geodetic.height.to_value(u.m))
        try:
            density = evaluate_atmosphere_inputs(
                inputs,
                altitude_m=height,
                geodetic_latitude_rad=latitude,
                longitude_rad=longitude,
                local_time_approximation=local_time_approximation,
                include_anomalous_oxygen=include_anomalous_oxygen,
            )
        except Nrlmsise00Error as error:
            raise AtmosphericDragError(f"atmospheric density input rejected: {error}") from error
        relative_itrs = _vector_si(itrs_velocity.to_value(u.m / u.s), "itrs_velocity")
        acceleration_itrs = drag_acceleration_si(
            density.density_kg_m3, cd, area, mass, relative_itrs
        )
        rotation = self.frames.itrs_to_gcrs_rotation(epoch)
        relative_gcrs = rotation @ relative_itrs
        acceleration_gcrs = rotation @ acceleration_itrs
        if not np.isfinite(relative_gcrs).all() or not np.isfinite(acceleration_gcrs).all():
            raise AtmosphericDragError("ITRS-to-GCRS rotation produced non-finite drag output")
        arrays = [
            position.to_value(u.m), velocity.to_value(u.m / u.s),
            itrs_position.to_value(u.m), itrs_velocity.to_value(u.m / u.s),
            relative_itrs, relative_gcrs, acceleration_itrs, acceleration_gcrs,
        ]
        frozen = []
        for array in arrays:
            copy = np.asarray(array, dtype=np.float64).copy()
            copy.setflags(write=False)
            frozen.append(copy)
        return AtmosphericDragResult(
            epoch_utc=inputs.utc_timestamp,
            gcrs_position_m=frozen[0], gcrs_velocity_m_s=frozen[1],
            itrs_position_m=frozen[2], itrs_velocity_m_s=frozen[3],
            geodetic_latitude_rad=latitude, longitude_rad=longitude, ellipsoid_height_m=height,
            relative_velocity_itrs_m_s=frozen[4], relative_velocity_gcrs_m_s=frozen[5],
            acceleration_itrs_m_s2=frozen[6], acceleration_gcrs_m_s2=frozen[7],
            density=density,
            driver_provenance=MappingProxyType(density.as_dict()["driver_provenance"]),
            eop_quality=MappingProxyType(dict(eop_quality)),
            parameters=MappingProxyType({"drag_coefficient": cd, "area_m2": area, "mass_kg": mass}),
        )
