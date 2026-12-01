"""Orekit-only point reference for TASK-20260909-019.

This module is deliberately evaluation-only.  Production drag uses Astropy's
fixed-EOP GCRS/ITRS transform plus the project C density kernel; this reference
uses Orekit native GCRF/ITRF PV transforms, ``OneAxisEllipsoid``, the Java
NRLMSISE reflection bridge, and ``IsotropicDrag``.
"""

from __future__ import annotations

from datetime import date
import math
from numbers import Real
from typing import Any

import jpype
import numpy as np
from astropy import units as u

from orbitforecast.dynamics.atmospheric_drag import AtmosphericDragError
from orbitforecast.infrastructure.atmosphere_inputs import AtmosphereInputs
from orbitforecast.infrastructure.orekit_frames import OrekitFrames
from orbitforecast.infrastructure.space_weather import SpaceWeatherError, parse_utc_timestamp
from orbitforecast.evaluation.atmosphere_density import orekit_density


def _real(value: object, name: str, *, positive: bool = False, nonnegative: bool = True) -> float:
    if isinstance(value, (bool, np.bool_)) or hasattr(value, "unit") or isinstance(value, (str, bytes)) or not isinstance(value, Real):
        raise AtmosphericDragError(f"{name} must be a unitless real SI scalar")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0) or (not positive and nonnegative and result < 0.0):
        qualifier = "positive" if positive else ("nonnegative" if nonnegative else "real")
        raise AtmosphericDragError(f"{name} must be finite and {qualifier}")
    return result


def _quantity(value: object, unit: u.UnitBase, name: str) -> np.ndarray:
    if not isinstance(value, u.Quantity):
        raise AtmosphericDragError(f"{name} requires an explicit Astropy Quantity")
    try:
        raw = np.asarray(value.to_value(unit), dtype=object)
    except u.UnitConversionError as error:
        raise AtmosphericDragError(f"{name} has incompatible units") from error
    if raw.shape != (3,) or any(isinstance(item, (bool, np.bool_)) or not isinstance(item, Real) for item in raw):
        raise AtmosphericDragError(f"{name} must be a finite non-boolean 3-vector")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise AtmosphericDragError(f"{name} must be finite")
    return result


def _java_density_inputs(inputs: AtmosphereInputs, longitude_rad: float, *, include_anomalous_oxygen: bool) -> dict[str, Any]:
    if not isinstance(inputs, AtmosphereInputs):
        raise AtmosphericDragError("inputs must be an AtmosphereInputs instance")
    if not isinstance(include_anomalous_oxygen, bool):
        raise AtmosphericDragError("include_anomalous_oxygen must be boolean")
    try:
        parse_utc_timestamp(inputs.utc_timestamp, label="AtmosphereInputs.utc_timestamp")
    except SpaceWeatherError as error:
        raise AtmosphericDragError("AtmosphereInputs.utc_timestamp is not strict UTC") from error
    seconds_text = inputs.utc_timestamp[17:]
    seconds_text = seconds_text[:-1] if seconds_text.endswith("Z") else seconds_text[:-6]
    if seconds_text.split(".", 1)[0] == "60":
        raise AtmosphericDragError("density convenience input rejects leap seconds")
    calendar = date.fromisoformat(inputs.utc_timestamp[:10])
    if inputs.utc_date != calendar.isoformat() or inputs.ap_slot != int(inputs.utc_timestamp[11:13]) // 3:
        raise AtmosphericDragError("AtmosphereInputs calendar or Ap slot disagrees with UTC timestamp")
    seconds = int(inputs.utc_timestamp[11:13]) * 3600.0 + int(inputs.utc_timestamp[14:16]) * 60.0 + float(seconds_text)
    longitude = _real(longitude_rad, "longitude_rad", nonnegative=False)
    if longitude < -math.pi or longitude > math.pi:
        raise AtmosphericDragError("longitude_rad is outside [-pi, pi]")
    return {
        "year": calendar.year, "doy": calendar.timetuple().tm_yday, "seconds_of_day": seconds,
        "longitude_rad": longitude,
        "local_solar_time_hours": (seconds / 3600.0 + math.degrees(longitude) / 15.0) % 24.0,
        "f107_daily": inputs.f107_daily, "f107_average": inputs.f107_average,
        "ap_mode": inputs.ap_mode, "ap_daily": inputs.ap_daily, "ap_history": inputs.ap_history,
        "include_anomalous_oxygen": include_anomalous_oxygen,
    }


def orekit_drag_point(
    gcrs_position: u.Quantity,
    gcrs_velocity: u.Quantity,
    inputs: AtmosphereInputs,
    *,
    drag_coefficient: object,
    area_m2: object,
    mass_kg: object,
    include_anomalous_oxygen: bool,
    frames: OrekitFrames | None = None,
) -> dict[str, Any]:
    """Compute an independent Orekit point result without calling production drag."""
    position = _quantity(gcrs_position, u.m, "gcrs_position")
    velocity = _quantity(gcrs_velocity, u.m / u.s, "gcrs_velocity")
    cd, area, mass = _real(drag_coefficient, "drag_coefficient"), _real(area_m2, "area_m2"), _real(mass_kg, "mass_kg", positive=True)
    try:
        epoch = parse_utc_timestamp(inputs.utc_timestamp, label="AtmosphereInputs.utc_timestamp")
    except SpaceWeatherError as error:
        raise AtmosphericDragError("AtmosphereInputs.utc_timestamp is not strict UTC") from error
    owned_frames = frames is None
    frames = frames if frames is not None else OrekitFrames(allow_prediction=False, simple_eop=True)
    if not isinstance(frames, OrekitFrames):
        raise AtmosphericDragError("frames must be an OrekitFrames instance")
    try:
        date_ = frames.absolute_date(epoch)
        itrs_r, itrs_v = frames.transform(position * u.m, velocity * (u.m / u.s), epoch, source="GCRS", target="ITRS")
        Vector3D = jpype.JClass("org.hipparchus.geometry.euclidean.threed.Vector3D")
        OneAxisEllipsoid = jpype.JClass("org.orekit.bodies.OneAxisEllipsoid")
        Constants = jpype.JClass("org.orekit.utils.Constants")
        ellipsoid = OneAxisEllipsoid(Constants.WGS84_EARTH_EQUATORIAL_RADIUS, Constants.WGS84_EARTH_FLATTENING, frames.frame("ITRF"))
        point = ellipsoid.transform(Vector3D(*map(float, itrs_r.to_value(u.m))), frames.frame("ITRF"), date_)
        latitude, longitude, height = float(point.getLatitude()), float(point.getLongitude()), float(point.getAltitude())
        density_values = _java_density_inputs(inputs, longitude, include_anomalous_oxygen=include_anomalous_oxygen)
        density = orekit_density(altitude_m=height, geodetic_latitude_rad=latitude, **density_values)
        PVCoordinates = jpype.JClass("org.orekit.utils.PVCoordinates")
        AbsolutePVCoordinates = jpype.JClass("org.orekit.utils.AbsolutePVCoordinates")
        SpacecraftState = jpype.JClass("org.orekit.propagation.SpacecraftState")
        IsotropicDrag = jpype.JClass("org.orekit.forces.drag.IsotropicDrag")
        pv = PVCoordinates(Vector3D(*map(float, itrs_r.to_value(u.m))), Vector3D(*map(float, itrs_v.to_value(u.m / u.s))))
        state = SpacecraftState(AbsolutePVCoordinates(frames.frame("ITRF"), date_, pv), mass)
        # Orekit's contract calls this the atmosphere-relative-to-spacecraft
        # velocity, i.e. -v_ITRF for a stationary co-rotating atmosphere.
        atmosphere_relative = Vector3D(*map(float, -itrs_v.to_value(u.m / u.s)))
        drag = IsotropicDrag(area, cd)
        # The native parameter-driver order is observable API: global drag
        # factor first, then drag coefficient.  Keep both explicit so the
        # reference cannot accidentally validate a different coefficient.
        parameters = jpype.JArray(jpype.JDouble)([1.0, cd])
        acceleration = drag.dragAcceleration(state, density, atmosphere_relative, parameters)
        acceleration_itrs = np.asarray([acceleration.getX(), acceleration.getY(), acceleration.getZ()], dtype=np.float64)
        transformed = frames.frame("ITRF").getTransformTo(frames.frame("GCRF"), date_).transformVector(acceleration)
        acceleration_gcrf = np.asarray([transformed.getX(), transformed.getY(), transformed.getZ()], dtype=np.float64)
        if not np.isfinite(acceleration_itrs).all() or not np.isfinite(acceleration_gcrf).all():
            raise RuntimeError("Orekit IsotropicDrag returned non-finite acceleration")
        return {
            "itrs_position_m": itrs_r.to_value(u.m).tolist(), "itrs_velocity_m_s": itrs_v.to_value(u.m / u.s).tolist(),
            "geodetic_wgs84": {"latitude_rad": latitude, "longitude_rad": longitude, "ellipsoid_height_m": height},
            "density_kg_m3": density, "relative_velocity_itrs_m_s": itrs_v.to_value(u.m / u.s).tolist(),
            "acceleration_itrs_m_s2": acceleration_itrs.tolist(), "acceleration_gcrf_m_s2": acceleration_gcrf.tolist(),
            "eop_quality": frames.check_eop(epoch),
            "conventions": {"frame": "Orekit GCRF/ITRF IERS_2010", "relative_velocity": "atmosphere minus spacecraft; passed as -v_ITRF", "force": "IsotropicDrag.dragAcceleration"},
        }
    finally:
        if owned_frames:
            frames.close()
