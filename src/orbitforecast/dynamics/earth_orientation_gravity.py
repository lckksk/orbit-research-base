"""Real Earth-orientation bridge for native 8x8 gravity backends.

Astropy supplies only the pinned ITRS-to-GCRS rotation for Tudat's custom
rotation model.  Orekit instead uses its own isolated GCRF/ITRF context; the
matrix is never transferred to Orekit.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time

from orbitforecast.dynamics.gravity_field import GravityField
from orbitforecast.dynamics.orekit_gravity import OrekitGravity
from orbitforecast.dynamics.tudat_gravity import (
    acceleration_terms_tudat,
    propagate_tudat_gravity,
)
from orbitforecast.infrastructure.orekit_frames import OrekitFrames
from orbitforecast.infrastructure.numeric_validation import reject_boolean_input
from orbitforecast.infrastructure.time_frames import TimeFrames


def _utc_scalar(value: Time) -> Time:
    if not isinstance(value, Time) or not value.isscalar or value.scale != "utc":
        raise ValueError("start_epoch_utc must be a scalar UTC Astropy Time")
    if not np.isfinite(value.jd1).all() or not np.isfinite(value.jd2).all():
        raise ValueError("start_epoch_utc must be finite")
    return value.copy()


def _positive_float(value: float, name: str) -> float:
    reject_boolean_input(value, name)
    if hasattr(value, "unit"):
        raise ValueError(f"{name} must be a unitless SI scalar")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


class EarthOrientationGravity:
    """Pinned UTC/TAI Earth-orientation boundary with two native gravities.

    The integration independent variable is an elapsed TAI/SI second from the
    supplied UTC epoch.  Tudat receives that local elapsed value only for this
    constant-ephemeris custom-rotation model; it is not a general replacement
    for Tudat's J2000-TDB epochs when time-dependent ephemerides are added.
    """

    def __init__(
        self,
        field: GravityField,
        start_epoch_utc: Time,
        *,
        iers_path: str | Path | None = None,
        leap_path: str | Path | None = None,
        rotation_derivative_step_s: float = 0.1,
    ) -> None:
        self.field = field
        self.start_epoch_utc = _utc_scalar(start_epoch_utc)
        self.rotation_derivative_step_s = _positive_float(
            rotation_derivative_step_s, "rotation_derivative_step_s"
        )
        kwargs: dict[str, Any] = {"allow_prediction": False}
        if iers_path is not None:
            kwargs["iers_path"] = Path(iers_path)
        if leap_path is not None:
            kwargs["leap_path"] = Path(leap_path)
        self.astropy_frames = TimeFrames(**kwargs)
        self.orekit_frames = OrekitFrames(**kwargs, simple_eop=True)
        self.orekit = OrekitGravity(
            field, frames=self.orekit_frames, start_epoch_utc=self.start_epoch_utc
        )
        self._rotation_cache: dict[float, np.ndarray] = {}
        self._evaluated_elapsed_seconds: set[float] = set()

    def close(self) -> None:
        self.orekit_frames.close()

    def __enter__(self):
        return self

    def __exit__(self, *_unused) -> None:
        self.close()

    def utc_at_elapsed(self, elapsed_seconds: float) -> Time:
        reject_boolean_input(elapsed_seconds, "elapsed_seconds")
        if hasattr(elapsed_seconds, "unit"):
            raise ValueError("elapsed_seconds must be a unitless SI scalar")
        seconds = float(elapsed_seconds)
        if not math.isfinite(seconds):
            raise ValueError("elapsed_seconds must be finite")
        result = self.astropy_frames.utc_after_tai_seconds(self.start_epoch_utc, seconds)
        self._evaluated_elapsed_seconds.add(seconds)
        return result

    def itrs_to_gcrs_matrix(self, elapsed_seconds: float) -> np.ndarray:
        """Astropy's exact-epoch body-fixed-to-inertial matrix for Tudat."""
        reject_boolean_input(elapsed_seconds, "elapsed_seconds")
        seconds = float(elapsed_seconds)
        if seconds not in self._rotation_cache:
            matrix = self.astropy_frames.itrs_to_gcrs_rotation(self.utc_at_elapsed(seconds))
            orthogonality = np.max(np.abs(matrix @ matrix.T - np.eye(3)))
            determinant = abs(float(np.linalg.det(matrix)) - 1.0)
            if orthogonality > 1.0e-12 or determinant > 1.0e-12:
                raise RuntimeError("Astropy ITRS-to-GCRS rotation violates the frozen matrix gate")
            self._rotation_cache[seconds] = matrix
        return self._rotation_cache[seconds].copy()

    def _preflight_rk4(self, elapsed_seconds: np.ndarray, step_s: float) -> None:
        """Gate every fixed-RK4 stage used by Orekit, not just output endpoints."""
        for start, target in zip(elapsed_seconds[:-1], elapsed_seconds[1:]):
            current = float(start)
            while current < float(target):
                width = min(step_s, float(target) - current)
                for offset in (0.0, 0.5 * width, width):
                    utc = self.utc_at_elapsed(current + offset)
                    self.orekit_frames.check_eop(utc)
                current += width

    def acceleration_terms(self, positions_m: np.ndarray, elapsed_seconds: float) -> dict[str, dict[str, np.ndarray]]:
        reject_boolean_input(positions_m, "positions_m")
        reject_boolean_input(elapsed_seconds, "elapsed_seconds")
        if not math.isfinite(float(elapsed_seconds)) or float(elapsed_seconds) < 0:
            raise ValueError("elapsed_seconds must be a finite nonnegative SI scalar")
        elapsed = float(elapsed_seconds)
        # The Tudat callback itself gates every numerical derivative/matrix
        # evaluation; this explicit call also gates Orekit's native date.
        self.utc_at_elapsed(elapsed)
        return {
            "tudat": acceleration_terms_tudat(
                positions_m, elapsed, field=self.field, rotation_rate_rad_s=0.0,
                custom_rotation_matrix=self.itrs_to_gcrs_matrix,
                rotation_derivative_step_s=self.rotation_derivative_step_s,
            ),
            "orekit": self.orekit.acceleration_terms(positions_m, elapsed),
        }

    def propagate(
        self, initial_state_si: np.ndarray, elapsed_seconds: np.ndarray, *, step_s: float
    ) -> dict[str, np.ndarray]:
        if not isinstance(initial_state_si, np.ndarray) or hasattr(initial_state_si, "unit"):
            raise ValueError("initial_state_si must be a unitless SI ndarray")
        reject_boolean_input(initial_state_si, "initial_state_si")
        if not isinstance(elapsed_seconds, np.ndarray) or hasattr(elapsed_seconds, "unit"):
            raise ValueError("elapsed_seconds must be a unitless SI ndarray")
        reject_boolean_input(elapsed_seconds, "elapsed_seconds")
        values = np.asarray(elapsed_seconds, dtype=np.float64)
        if values.ndim != 1 or values.size < 2 or values[0] != 0.0 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
            raise ValueError("elapsed_seconds must start at zero and increase strictly")
        step = _positive_float(step_s, "step_s")
        self._preflight_rk4(values, step)
        return {
            "tudat": propagate_tudat_gravity(
                initial_state_si, values, field=self.field, rotation_rate_rad_s=0.0,
                degree=8, order=8, step_s=step,
                custom_rotation_matrix=self.itrs_to_gcrs_matrix,
                rotation_derivative_step_s=self.rotation_derivative_step_s,
            ),
            "orekit": self.orekit.propagate(
                initial_state_si, values, degree=8, order=8, step_s=step
            ),
        }

    def manifest(self) -> dict[str, Any]:
        matrices = list(self._rotation_cache.values())
        return {
            "start_epoch_utc": self.start_epoch_utc.isot,
            "integration_time": "elapsed TAI/SI seconds; Astropy maps TAI TimeDelta back to UTC",
            "tudat": {
                "rotation": "Astropy fixed-IERS ITRS-to-GCRS exact-epoch matrix; body-fixed to inertial",
                "derivative": f"Tudat second-order numerical derivative with {self.rotation_derivative_step_s} s SI step",
                "cache": "exact elapsed epochs only; no sparse interpolation",
                "time_scope": "local elapsed seconds only with constant Earth ephemeris/custom rotation; not a general J2000-TDB epoch substitution",
                "matrix_max_orthogonality_error": max((float(np.max(np.abs(m @ m.T - np.eye(3)))) for m in matrices), default=0.0),
                "matrix_max_det_error": max((abs(float(np.linalg.det(m)) - 1.0) for m in matrices), default=0.0),
            },
            "astropy": self.astropy_frames.manifest,
            "orekit_frames": self.orekit_frames.manifest,
            "orekit_gravity": self.orekit.manifest(),
            "evaluated_elapsed_seconds": sorted(self._evaluated_elapsed_seconds),
        }
