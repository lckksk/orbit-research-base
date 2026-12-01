"""EGM96/DE440/drag propagation with native Tudat plus analytic Orekit SRP.

The Tudat path installs the unocculted cannonball radiation-pressure model in
the same resident system as gravity and third bodies.  Its Python callback
adds only ``(nu - 1)`` times the matching unocculted force, together with
atmospheric drag.  Orekit receives an independently evaluated disc-overlap force from
its existing state-force bridge.  Both paths query the backend's DE440 Sun
state at each force evaluation.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

from orbitforecast.dynamics.gravity_drag import GravityDrag, _real, _state, _times
from orbitforecast.dynamics.solar_radiation_pressure import (
    EARTH_RADIUS_M,
    REFERENCE_DISTANCE_M,
    REFERENCE_PRESSURE_N_M2,
    SUN_RADIUS_M,
)
from orbitforecast.dynamics.srp_propagation import (
    DEFAULT_AREA_M2,
    DEFAULT_MASS_KG,
    DEFAULT_REFLECTION_COEFFICIENT,
    stable_shadow_correction_acceleration,
    unocculted_cannonball_acceleration,
)


def _srp_scalar(value: object, name: str, *, positive: bool = False) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or hasattr(value, "unit")
        or isinstance(value, (str, bytes))
        or not isinstance(value, Real)
    ):
        raise ValueError(f"{name} must be a unitless real SI scalar")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0) or (not positive and result < 0.0):
        raise ValueError(f"{name} must be finite and " + ("positive" if positive else "nonnegative"))
    return result


def _sun_position(state: object) -> np.ndarray:
    if not isinstance(state, np.ndarray) or hasattr(state, "unit"):
        raise ValueError("sun state must be a unitless SI ndarray with shape (6,)")
    raw = np.asarray(state, dtype=object)
    if raw.shape != (6,) or any(
        isinstance(value, (bool, np.bool_)) or hasattr(value, "unit") or not isinstance(value, Real)
        for value in raw
    ):
        raise ValueError("sun state must contain finite real non-boolean SI values")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("sun state must be finite")
    return result


class GravityDragSrp(GravityDrag):
    """Extend :class:`GravityDrag` with the frozen hybrid SRP model."""

    def __init__(
        self,
        gravity,
        *,
        weather_fixture,
        as_of: str = "2024-03-02T00:00:00Z",
        drag_coefficient: object = 2.2,
        area_m2: object = DEFAULT_AREA_M2,
        mass_kg: object = DEFAULT_MASS_KG,
        srp_area_m2: object | None = None,
        reflection_coefficient: object = DEFAULT_REFLECTION_COEFFICIENT,
        earth_radius_m: object = EARTH_RADIUS_M,
        sun_radius_m: object = SUN_RADIUS_M,
        reference_distance_m: object = REFERENCE_DISTANCE_M,
        reference_pressure_n_m2: object = REFERENCE_PRESSURE_N_M2,
    ) -> None:
        super().__init__(
            gravity,
            weather_fixture=weather_fixture,
            as_of=as_of,
            drag_coefficient=drag_coefficient,
            area_m2=area_m2,
            mass_kg=mass_kg,
        )
        self.srp_area_m2 = _srp_scalar(area_m2 if srp_area_m2 is None else srp_area_m2, "srp_area_m2")
        self.srp_mass_kg = _srp_scalar(mass_kg, "mass_kg", positive=True)
        self.reflection_coefficient = _srp_scalar(reflection_coefficient, "reflection_coefficient")
        self.earth_radius_m = _srp_scalar(earth_radius_m, "earth_radius_m", positive=True)
        self.sun_radius_m = _srp_scalar(sun_radius_m, "sun_radius_m", positive=True)
        self.reference_distance_m = _srp_scalar(reference_distance_m, "reference_distance_m", positive=True)
        self.reference_pressure_n_m2 = _srp_scalar(reference_pressure_n_m2, "reference_pressure_n_m2", positive=True)
        self._native_srp_settings = {
            "mass_kg": self.srp_mass_kg,
            "area_m2": self.srp_area_m2,
            "reflection_coefficient": self.reflection_coefficient,
            "reference_distance_m": self.reference_distance_m,
            "reference_pressure_n_m2": self.reference_pressure_n_m2,
            "sun_radius_m": self.sun_radius_m,
        }
        self._srp_records: list[dict[str, object]] = []

    def _orekit_srp_terms(self, state: np.ndarray, sun_state: np.ndarray) -> dict[str, object]:
        """Independent 50-digit apparent-disc lens and inverse-square pressure.

        This is the classical two-circle intersection formula, not the
        production stable-segment implementation. A private arithmetic context
        avoids altering mpmath's global precision in callers or diagnostics.
        Only constants and the geometric model are shared with production.
        """
        from mpmath import mp

        ctx = mp.clone()
        ctx.dps = 50
        r = [ctx.mpf(float(x)) for x in state[:3]]
        d = [ctx.mpf(float(s)) - x for s, x in zip(sun_state[:3], r)]
        radius = ctx.sqrt(ctx.fsum(x*x for x in r))
        distance = ctx.sqrt(ctx.fsum(x*x for x in d))
        if radius <= self.earth_radius_m or distance <= self.sun_radius_m:
            raise ValueError("SRP geometry requires spacecraft outside Earth and Sun")
        if radius + self.earth_radius_m >= distance - self.sun_radius_m:
            raise ValueError("SRP geometry requires Earth on the near side of the Sun")
        a = ctx.asin(ctx.mpf(self.sun_radius_m) / distance)
        b = ctx.asin(ctx.mpf(self.earth_radius_m) / radius)
        cosine = -ctx.fsum(x*y for x, y in zip(r, d)) / (radius * distance)
        theta = ctx.acos(max(ctx.mpf(-1), min(ctx.mpf(1), cosine)))
        if theta >= a + b:
            nu = ctx.mpf(1)
        elif theta <= abs(b - a):
            nu = 1 - (min(a, b) / a)**2
        else:
            angle_a = ctx.acos((theta**2 + a**2 - b**2) / (2*theta*a))
            angle_b = ctx.acos((theta**2 + b**2 - a**2) / (2*theta*b))
            product = (-theta+a+b)*(theta+a-b)*(theta-a+b)*(theta+a+b)
            overlap = a*a*angle_a + b*b*angle_b - ctx.sqrt(product)/2
            nu = 1 - overlap / (ctx.pi*a*a)
        scale = (-ctx.mpf(self.reference_pressure_n_m2) * self.reference_distance_m**2
                 * self.reflection_coefficient * self.srp_area_m2 / self.srp_mass_kg / distance**3)
        unocculted = np.array([float(scale*x) for x in d])
        total = np.array([float(nu*scale*x) for x in d])
        return {"unocculted": unocculted, "correction": total-unocculted,
                "total": total, "illumination": float(nu), "sun_state": sun_state}

    def _srp_terms(self, backend: str, elapsed: float, state: np.ndarray) -> dict[str, object]:
        if backend not in {"tudat", "orekit"}:
            raise ValueError("backend must be tudat or orekit")
        sun_state = _sun_position(self.gravity.sun_state(backend, elapsed))
        if backend == "orekit":
            return self._orekit_srp_terms(state, sun_state)
        unocculted = unocculted_cannonball_acceleration(
            state[:3],
            sun_state[:3],
            mass_kg=self.srp_mass_kg,
            area_m2=self.srp_area_m2,
            reflection_coefficient=self.reflection_coefficient,
            reference_distance_m=self.reference_distance_m,
            reference_pressure_n_m2=self.reference_pressure_n_m2,
        )
        correction, illumination = stable_shadow_correction_acceleration(
            state[:3],
            sun_state[:3],
            mass_kg=self.srp_mass_kg,
            area_m2=self.srp_area_m2,
            reflection_coefficient=self.reflection_coefficient,
            reference_distance_m=self.reference_distance_m,
            reference_pressure_n_m2=self.reference_pressure_n_m2,
            earth_radius_m=self.earth_radius_m,
            sun_radius_m=self.sun_radius_m,
        )
        return {
            "unocculted": unocculted,
            "correction": correction,
            "total": np.asarray(unocculted + correction, dtype=np.float64),
            "illumination": illumination,
            "sun_state": sun_state,
        }

    def srp_acceleration(self, backend: str, elapsed_seconds: object, state_si: object) -> np.ndarray:
        elapsed = _real(elapsed_seconds, "elapsed_seconds")
        state = _state(state_si)
        terms = self._srp_terms(backend, elapsed, state)
        self._srp_records.append(
            {
                "backend": backend,
                "elapsed_s": elapsed,
                "state": state.copy(),
                "sun_state": np.asarray(terms["sun_state"], dtype=np.float64).copy(),
                "illumination": float(terms["illumination"]),
            }
        )
        value = np.asarray(terms["correction"] if backend == "tudat" else terms["total"], dtype=np.float64)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise RuntimeError("SRP callback returned an invalid SI 3-vector")
        return value

    def state_update_evidence(self) -> dict[str, object]:
        """Summarize live-state and repeated-time observations from callbacks."""
        result: dict[str, object] = {}
        for backend in ("tudat", "orekit"):
            records = [item for item in self._srp_records if item["backend"] == backend]
            repeated_time_state_changes = 0
            state_changes = 0
            sun_changes = 0
            for previous, current in zip(records, records[1:]):
                previous_state = np.asarray(previous["state"], dtype=np.float64)
                current_state = np.asarray(current["state"], dtype=np.float64)
                previous_sun = np.asarray(previous["sun_state"], dtype=np.float64)
                current_sun = np.asarray(current["sun_state"], dtype=np.float64)
                changed_state = not np.array_equal(previous_state, current_state)
                changed_sun = not np.array_equal(previous_sun, current_sun)
                state_changes += int(changed_state)
                sun_changes += int(changed_sun)
                if previous["elapsed_s"] == current["elapsed_s"] and changed_state:
                    repeated_time_state_changes += 1
            result[backend] = {
                "callback_calls": len(records),
                "changed_state_between_callbacks": state_changes > 0,
                "changed_sun_between_callbacks": sun_changes > 0,
                "changed_state_at_repeated_time": repeated_time_state_changes > 0,
                "records_retained": len(records),
            }
        return result

    def acceleration(self, backend: str, elapsed_seconds: object, state_si: object) -> np.ndarray:
        drag = super().acceleration(backend, elapsed_seconds, state_si)
        srp = self.srp_acceleration(backend, elapsed_seconds, state_si)
        total = np.asarray(drag + srp, dtype=np.float64)
        if not np.isfinite(total).all():
            raise RuntimeError("combined drag/SRP callback returned a non-finite SI 3-vector")
        return total

    def propagate(
        self,
        initial_state_si: object,
        elapsed_seconds: np.ndarray,
        *,
        step_s: object,
        orekit_step_s: object | None = None,
        backends: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        initial = _state(initial_state_si, "initial_state_si")
        times = _times(elapsed_seconds)
        step = _real(step_s, "step_s", positive=True)
        if backends is None:
            selected = ("tudat", "orekit")
        elif isinstance(backends, str) or not isinstance(backends, (tuple, list)):
            raise ValueError("backends must contain unique values from ('tudat', 'orekit')")
        else:
            selected = tuple(backends)
        if not selected or any(not isinstance(item, str) or item not in ("tudat", "orekit") for item in selected):
            raise ValueError("backends must contain unique values from ('tudat', 'orekit')")
        if len(set(selected)) != len(selected):
            raise ValueError("backends must contain unique values from ('tudat', 'orekit')")
        orekit_step = None
        if "orekit" in selected:
            orekit_step = None if orekit_step_s is None else _real(orekit_step_s, "orekit_step_s", positive=True)
        kwargs = {
            "step_s": step,
            "tudat_srp_settings": self._native_srp_settings,
            "backends": selected,
        }
        if "tudat" in selected:
            kwargs["tudat_state_acceleration"] = self.callback("tudat")
        if "orekit" in selected:
            kwargs["orekit_state_acceleration"] = self.callback("orekit")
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
            drag = super().acceleration(backend, elapsed, state)
            srp = np.asarray(self._srp_terms(backend, elapsed, state)["total"], dtype=np.float64)
            terms["drag"] = drag
            terms["srp"] = srp
            terms["total"] = terms["earth"] + terms["sun"] + terms["moon"] + drag + srp
            result[backend] = terms
        return result

    def manifest(self) -> dict[str, object]:
        return {
            "method": "native_unocculted_tudat_plus_state_aware_shadow_correction",
            "native_occultor_map": {},
            "orekit_method": "independent_50_digit_disc_lens_and_inverse_square_state_force_bridge",
            "shared_reference_limitations": "constants, uniform apparent discs, spherical Earth and DE440 resource; no shared SRP or shadow evaluation kernel",
            "constants": {
                "earth_radius_m": self.earth_radius_m,
                "sun_radius_m": self.sun_radius_m,
                "reference_distance_m": self.reference_distance_m,
                "reference_pressure_n_m2": self.reference_pressure_n_m2,
                "area_m2": self.srp_area_m2,
                "mass_kg": self.srp_mass_kg,
                "reflection_coefficient": self.reflection_coefficient,
            },
            "sun_input": "backend-native DE440 Earth-centred state at each force evaluation",
        }


__all__ = ["GravityDragSrp"]
