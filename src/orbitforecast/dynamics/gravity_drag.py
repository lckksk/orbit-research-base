"""Short-arc gravity plus no-wind atmospheric-drag bridge (TASK-020).

This narrow adapter keeps the two native propagators independent: Tudat calls
the project Astropy/C drag point kernel and Orekit calls its Java point kernel.
Weather is rebuilt at every requested RK stage from the stage's absolute UTC.
"""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
from astropy import units as u

from orbitforecast.dynamics.atmospheric_drag import AtmosphericDrag
from orbitforecast.dynamics.combined_gravity import CombinedGravity
from orbitforecast.evaluation.drag_regression import orekit_drag_point
from orbitforecast.infrastructure.atmosphere_inputs import AtmosphereInputs, build_causal_atmosphere_inputs
from orbitforecast.infrastructure.space_weather import SpaceWeatherSnapshot, load_space_weather_snapshot


def _real(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or hasattr(value, "unit") or isinstance(value, (str, bytes)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a unitless real SI scalar")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0) or (not positive and result < 0.0):
        raise ValueError(f"{name} must be finite and " + ("positive" if positive else "nonnegative"))
    return result


def _state(value: object, name: str = "state_si") -> np.ndarray:
    if not isinstance(value, np.ndarray) or hasattr(value, "unit"):
        raise ValueError(f"{name} must be a unitless SI ndarray")
    raw = np.asarray(value, dtype=object)
    if raw.shape != (6,) or any(isinstance(item, (bool, np.bool_)) or not isinstance(item, Real) for item in raw):
        raise ValueError(f"{name} must be a finite non-boolean SI shape-(6,) ndarray")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all() or np.linalg.norm(result[:3]) == 0.0:
        raise ValueError(f"{name} must be finite with nonzero position")
    return result


def _times(value: object) -> np.ndarray:
    if not isinstance(value, np.ndarray) or hasattr(value, "unit"):
        raise ValueError("elapsed_seconds must be a unitless SI ndarray")
    raw = np.asarray(value, dtype=object)
    if raw.ndim != 1 or raw.size < 2 or any(isinstance(item, (bool, np.bool_)) or not isinstance(item, Real) for item in raw):
        raise ValueError("elapsed_seconds must be a finite non-boolean SI 1-D ndarray")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all() or result[0] != 0.0 or np.any(np.diff(result) <= 0.0):
        raise ValueError("elapsed_seconds must be finite, strictly increasing, and start at zero")
    return result


class GravityDrag:
    """Attach TASK-019 drag to an entered :class:`CombinedGravity` model."""

    def __init__(
        self,
        gravity: CombinedGravity,
        *,
        weather_fixture: str | Path,
        as_of: str = "2024-03-02T00:00:00Z",
        drag_coefficient: object = 2.2,
        area_m2: object = 20.0,
        mass_kg: object = 100.0,
    ) -> None:
        if not isinstance(gravity, CombinedGravity):
            raise ValueError("gravity must be an entered CombinedGravity")
        gravity._require_entered()
        self.gravity = gravity
        root = Path(weather_fixture)
        self.snapshot: SpaceWeatherSnapshot = load_space_weather_snapshot(root / "primary.csv", root / "primary.metadata.json")
        self.as_of = str(as_of)
        self.drag_coefficient = _real(drag_coefficient, "drag_coefficient")
        self.area_m2 = _real(area_m2, "area_m2")
        self.mass_kg = _real(mass_kg, "mass_kg", positive=True)
        self.production = AtmosphericDrag(frames=gravity.bridge.astropy_frames)

    def inputs_at(self, elapsed_seconds: object) -> AtmosphereInputs:
        elapsed = _real(elapsed_seconds, "elapsed_seconds")
        utc = self.gravity.utc_at_elapsed(elapsed)
        # The fixture is a known snapshot replay.  Rebuild rather than mutate
        # inputs so current Ap and every provenance source match the RK stage.
        return build_causal_atmosphere_inputs(
            [self.snapshot], utc_timestamp=utc.isot + "Z", as_of=self.as_of,
            allowed_flux_types={"OBS"}, ap_mode="storm", average_strategy="last81_approximation",
        )

    def _production_point(self, elapsed: float, state: np.ndarray) -> dict[str, Any]:
        inputs = self.inputs_at(elapsed)
        return self.production.evaluate(
            state[:3] * u.m, state[3:] * (u.m / u.s), inputs,
            drag_coefficient=self.drag_coefficient, area_m2=self.area_m2, mass_kg=self.mass_kg,
            local_time_approximation="utc_mean_solar_time_approximation", include_anomalous_oxygen=True,
        ).as_dict()

    def _reference_point(self, elapsed: float, state: np.ndarray) -> dict[str, Any]:
        inputs = self.inputs_at(elapsed)
        return orekit_drag_point(
            state[:3] * u.m, state[3:] * (u.m / u.s), inputs,
            drag_coefficient=self.drag_coefficient, area_m2=self.area_m2, mass_kg=self.mass_kg,
            include_anomalous_oxygen=True, frames=self.gravity.bridge.orekit_frames,
        )

    def acceleration(self, backend: str, elapsed_seconds: object, state_si: object) -> np.ndarray:
        if backend not in {"tudat", "orekit"}:
            raise ValueError("backend must be tudat or orekit")
        elapsed = _real(elapsed_seconds, "elapsed_seconds")
        state = _state(state_si)
        point = self._production_point(elapsed, state) if backend == "tudat" else self._reference_point(elapsed, state)
        values = point["acceleration"]["gcrs_m_s2"] if backend == "tudat" else point["acceleration_gcrf_m_s2"]
        result = np.asarray(values, dtype=np.float64)
        if result.shape != (3,) or not np.isfinite(result).all():
            raise RuntimeError("drag point kernel returned an invalid SI 3-vector")
        return result

    def callback(self, backend: str):
        return lambda elapsed, state: self.acceleration(backend, elapsed, state)

    def propagate(
        self,
        initial_state_si: object,
        elapsed_seconds: np.ndarray,
        *,
        step_s: object,
        orekit_step_s: object | None = None,
    ) -> dict[str, np.ndarray]:
        initial = _state(initial_state_si, "initial_state_si")
        times = _times(elapsed_seconds)
        step = _real(step_s, "step_s", positive=True)
        orekit_step = None if orekit_step_s is None else _real(orekit_step_s, "orekit_step_s", positive=True)
        kwargs = {
            "step_s": step,
            "tudat_state_acceleration": self.callback("tudat"),
            "orekit_state_acceleration": self.callback("orekit"),
        }
        if orekit_step is not None:
            kwargs["orekit_step_s"] = orekit_step
        return self.gravity.propagate(initial, times, **kwargs)

    def force_terms(self, elapsed_seconds: object, state_si: object) -> dict[str, dict[str, np.ndarray]]:
        elapsed = _real(elapsed_seconds, "elapsed_seconds")
        state = _state(state_si)
        gravity = self.gravity.acceleration_terms(state[:3][None, :], elapsed)
        result: dict[str, dict[str, np.ndarray]] = {}
        for backend in ("tudat", "orekit"):
            terms = {name: np.asarray(values[0], dtype=np.float64) for name, values in gravity[backend].items()}
            terms["drag"] = self.acceleration(backend, elapsed, state)
            terms["total"] = terms["earth"] + terms["sun"] + terms["moon"] + terms["drag"]
            result[backend] = terms
        return result

    def trajectory_diagnostics(self, backend: str, elapsed_seconds: np.ndarray, states: np.ndarray) -> list[dict[str, object]]:
        rows = []
        for elapsed, state in zip(elapsed_seconds, states, strict=True):
            point = self._production_point(float(elapsed), state) if backend == "tudat" else self._reference_point(float(elapsed), state)
            if backend == "tudat":
                density = point["density"]["density_kg_m3"]
                relative = point["relative_velocity"]["itrs_m_s"]
                acceleration = point["acceleration"]["itrs_m_s2"]
                provenance = point["driver_provenance"]
            else:
                density, relative, acceleration = point["density_kg_m3"], point["relative_velocity_itrs_m_s"], point["acceleration_itrs_m_s2"]
                provenance = self.inputs_at(float(elapsed)).as_dict()
            rows.append({"elapsed_s": float(elapsed), "utc": self.gravity.utc_at_elapsed(float(elapsed)).isot + "Z", "density_kg_m3": density, "relative_velocity_itrs_m_s": relative, "drag_itrs_m_s2": acceleration, "weather": provenance, "dissipation_dot": float(np.dot(acceleration, relative))})
        return rows
