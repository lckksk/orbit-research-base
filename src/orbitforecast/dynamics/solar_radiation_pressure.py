"""Point cannonball solar-radiation pressure with a spherical Earth eclipse.

The public boundary is deliberately time-free: callers provide geocentric,
ICRF-axis SI positions of the spacecraft and Sun at one common instant.  The
eclipse approximation is overlap of uniform apparent circular discs, not a
radiative-transfer, atmospheric, or multi-occultor model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np


EARTH_RADIUS_M = 6_378_137.0
SUN_RADIUS_M = 695_700_000.0
REFERENCE_DISTANCE_M = 149_597_870_700.0
REFERENCE_PRESSURE_N_M2 = 4.56e-6


class SolarRadiationPressureError(ValueError):
    """Raised when a point-SRP input is not an unambiguous finite SI value."""


def _scalar(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or hasattr(value, "unit") or isinstance(value, (str, bytes)) or not isinstance(value, Real):
        raise SolarRadiationPressureError(f"{name} must be a unitless real SI scalar")
    converted = float(value)
    if not math.isfinite(converted) or (positive and converted <= 0.0) or (not positive and converted < 0.0):
        qualifier = "positive" if positive else "nonnegative"
        raise SolarRadiationPressureError(f"{name} must be finite and {qualifier}")
    return converted


def _vector(value: object, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise SolarRadiationPressureError(f"{name} must be a finite unitless SI ndarray with shape (3,)")
    if isinstance(value, (bool, np.bool_)) or hasattr(value, "unit") or isinstance(value, (str, bytes)):
        raise SolarRadiationPressureError(f"{name} must be a finite unitless SI ndarray with shape (3,)")
    raw = np.asarray(value, dtype=object)
    if raw.shape != (3,):
        raise SolarRadiationPressureError(f"{name} must have shape (3,)")
    if any(isinstance(item, (bool, np.bool_)) or hasattr(item, "unit") or not isinstance(item, Real) for item in raw):
        raise SolarRadiationPressureError(f"{name} must contain finite real non-boolean SI values")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise SolarRadiationPressureError(f"{name} must be finite")
    return result


def _small_segment_area(radius: float, half_angle: float) -> float:
    """Area of a circular cap with stable behaviour at a zero-angle contact."""
    if half_angle < 1.0e-3:
        square = half_angle * half_angle
        # phi - sin(phi)cos(phi), evaluated through phi^7, avoids subtracting
        # nearly equal binary64 values in the contract's ±1e-8-rad probes.
        reduced = half_angle * square * (2.0 / 3.0 - 2.0 * square / 15.0 + 4.0 * square * square / 315.0)
    else:
        reduced = half_angle - math.sin(half_angle) * math.cos(half_angle)
    return radius * radius * reduced


def _partial_overlap_area(alpha: float, beta: float, theta: float) -> float:
    """Stable lens area for strict partial overlap of apparent circular discs."""
    sun_chord = (theta * theta + alpha * alpha - beta * beta) / (2.0 * theta)
    earth_chord = (theta * theta + beta * beta - alpha * alpha) / (2.0 * theta)
    if beta >= alpha:
        # Earth contains nearly all of the Sun at internal contact.  Compute
        # the *uncovered* Sun cap from small segments, then subtract once from
        # the full Sun disc; this avoids the unstable three-large-term lens.
        sun_outside = _small_segment_area(alpha, math.acos(float(np.clip(-sun_chord / alpha, -1.0, 1.0))))
        earth_outside = _small_segment_area(beta, math.acos(float(np.clip(earth_chord / beta, -1.0, 1.0))))
        overlap = math.pi * alpha * alpha - (sun_outside - earth_outside)
    else:
        # Symmetric case: the smaller Earth disc is nearly contained by Sun.
        sun_outside = _small_segment_area(alpha, math.acos(float(np.clip(sun_chord / alpha, -1.0, 1.0))))
        earth_outside = _small_segment_area(beta, math.acos(float(np.clip(-earth_chord / beta, -1.0, 1.0))))
        overlap = math.pi * beta * beta - (earth_outside - sun_outside)
    tolerance = 128.0 * np.finfo(np.float64).eps * math.pi * max(alpha, beta) ** 2
    if -tolerance <= overlap < 0.0:
        return 0.0
    maximum = math.pi * min(alpha, beta) ** 2
    if maximum < overlap <= maximum + tolerance:
        return maximum
    if not math.isfinite(overlap) or not 0.0 <= overlap <= maximum:
        raise SolarRadiationPressureError("partial eclipse overlap is not finite and bounded")
    return overlap


def _norm(vector: np.ndarray, name: str) -> float:
    result = math.hypot(*map(float, vector))
    if not math.isfinite(result) or result == 0.0:
        raise SolarRadiationPressureError(f"{name} must have a finite nonzero norm")
    return result


@dataclass(frozen=True)
class EclipseGeometry:
    """Finite angular diagnostics for the fixed spherical-disc approximation."""

    sun_distance_m: float
    earth_distance_m: float
    sun_angular_radius_rad: float
    earth_angular_radius_rad: float
    separation_angle_rad: float
    lighting_ratio: float

    def as_dict(self) -> dict[str, float]:
        return {
            "sun_distance_m": self.sun_distance_m,
            "earth_distance_m": self.earth_distance_m,
            "sun_angular_radius_rad": self.sun_angular_radius_rad,
            "earth_angular_radius_rad": self.earth_angular_radius_rad,
            "separation_angle_rad": self.separation_angle_rad,
            "lighting_ratio": self.lighting_ratio,
        }


@dataclass(frozen=True)
class SolarRadiationPressureResult:
    """Point result; returned arrays are detached float64 values."""

    acceleration_m_s2: np.ndarray
    geometry: EclipseGeometry

    def as_dict(self) -> dict[str, object]:
        return {"acceleration_m_s2": self.acceleration_m_s2.tolist(), "geometry": self.geometry.as_dict()}


def eclipse_geometry(
    spacecraft_position_m: object,
    sun_position_m: object,
    *,
    earth_radius_m: object = EARTH_RADIUS_M,
    sun_radius_m: object = SUN_RADIUS_M,
) -> EclipseGeometry:
    """Return the uniform-disc lighting ratio and its diagnostic geometry.

    The conservative domain requires Earth to lie entirely on the near side of
    the Sun as seen from the spacecraft.  This prevents an Earth behind the
    spacecraft from being treated as an occultor.
    """
    r = _vector(spacecraft_position_m, "spacecraft_position_m")
    s = _vector(sun_position_m, "sun_position_m")
    earth_radius = _scalar(earth_radius_m, "earth_radius_m", positive=True)
    sun_radius = _scalar(sun_radius_m, "sun_radius_m", positive=True)
    earth_distance = _norm(r, "spacecraft_position_m")
    if earth_distance <= earth_radius:
        raise SolarRadiationPressureError("spacecraft_position_m must be strictly outside the Earth surface")
    d = s - r
    sun_distance = _norm(d, "sun_position_m - spacecraft_position_m")
    if sun_distance <= sun_radius:
        raise SolarRadiationPressureError("spacecraft must be strictly outside the Sun surface")
    if not earth_distance + earth_radius < sun_distance - sun_radius:
        raise SolarRadiationPressureError("Earth is not entirely on the Sun-near side for this eclipse geometry")

    alpha = math.asin(sun_radius / sun_distance)
    beta = math.asin(earth_radius / earth_distance)
    cosine = float(np.dot(d / sun_distance, -r / earth_distance))
    # The arguments are normalized finite vectors; clipping only repairs a
    # last-bit dot-product excursion and cannot admit invalid geometry.
    theta = math.acos(float(np.clip(cosine, -1.0, 1.0)))
    if theta >= alpha + beta:
        overlap = 0.0
    elif theta <= abs(beta - alpha):
        overlap = math.pi * min(alpha, beta) ** 2
    else:
        overlap = _partial_overlap_area(alpha, beta, theta)
    lighting = 1.0 - overlap / (math.pi * alpha * alpha)
    tolerance = 1.0e-10
    if -tolerance <= lighting < 0.0:
        lighting = 0.0
    elif 1.0 < lighting <= 1.0 + tolerance:
        lighting = 1.0
    if not math.isfinite(lighting) or not 0.0 <= lighting <= 1.0:
        raise SolarRadiationPressureError("eclipse geometry produced an invalid lighting ratio")
    return EclipseGeometry(sun_distance, earth_distance, alpha, beta, theta, float(lighting))


def evaluate_solar_radiation_pressure(
    spacecraft_position_m: object,
    sun_position_m: object,
    *,
    mass_kg: object,
    area_m2: object,
    reflection_coefficient: object,
    reference_distance_m: object = REFERENCE_DISTANCE_M,
    reference_pressure_n_m2: object = REFERENCE_PRESSURE_N_M2,
    earth_radius_m: object = EARTH_RADIUS_M,
    sun_radius_m: object = SUN_RADIUS_M,
) -> SolarRadiationPressureResult:
    """Evaluate ``-nu P_ref (D_ref/D)^2 Cr A/m * (s-r)/D`` in SI."""
    mass = _scalar(mass_kg, "mass_kg", positive=True)
    area = _scalar(area_m2, "area_m2")
    coefficient = _scalar(reflection_coefficient, "reflection_coefficient")
    reference_distance = _scalar(reference_distance_m, "reference_distance_m", positive=True)
    reference_pressure = _scalar(reference_pressure_n_m2, "reference_pressure_n_m2", positive=True)
    r = _vector(spacecraft_position_m, "spacecraft_position_m")
    s = _vector(sun_position_m, "sun_position_m")
    geometry = eclipse_geometry(r, s, earth_radius_m=earth_radius_m, sun_radius_m=sun_radius_m)
    direction = (s - r) / geometry.sun_distance_m
    if area == 0.0 or coefficient == 0.0 or geometry.lighting_ratio == 0.0:
        acceleration = np.zeros(3, dtype=np.float64)
    else:
        scale = -geometry.lighting_ratio * reference_pressure * (reference_distance / geometry.sun_distance_m) ** 2 * coefficient * area / mass
        acceleration = np.asarray(scale * direction, dtype=np.float64)
    if acceleration.shape != (3,) or not np.isfinite(acceleration).all():
        raise SolarRadiationPressureError("solar-radiation-pressure acceleration is not finite")
    acceleration.setflags(write=False)
    return SolarRadiationPressureResult(acceleration, geometry)


def solar_radiation_pressure_acceleration(*args: object, **kwargs: object) -> np.ndarray:
    """Convenience accessor for callers needing only the SI acceleration."""
    return evaluate_solar_radiation_pressure(*args, **kwargs).acceleration_m_s2.copy()
