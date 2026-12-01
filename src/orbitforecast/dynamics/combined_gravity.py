"""Real-Earth EGM96 gravity combined with time-varying DE440 Sun/Moon forces.

This is intentionally a narrow bridge: Tudat owns the RKF78 propagation and
custom-ephemeris force evaluation, while Orekit owns its RK4 propagation and
native ``ThirdBodyAttraction`` instances.  The two backends share frozen input
files but do not share third-body force arrays: Tudat queries CSPICE and Orekit
queries the independent jplephem Type-2 segments.
"""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import jpype
import numpy as np
from astropy.time import Time

from orbitforecast.dynamics.earth_orientation_gravity import EarthOrientationGravity
from orbitforecast.dynamics.gravity_field import GravityField
from orbitforecast.dynamics.tudat_gravity import (
    acceleration_terms_tudat,
    propagate_tudat_gravity,
)
from orbitforecast.infrastructure.numeric_validation import reject_boolean_input
from orbitforecast.infrastructure.solar_system_ephemeris import (
    MOON_MU_M3_S2,
    SUN_MU_M3_S2,
    SolarSystemEphemeris,
)


_BODY_NAMES = {"sun": "Sun", "moon": "Moon"}
_MUS = {"Sun": SUN_MU_M3_S2, "Moon": MOON_MU_M3_S2}
_VALID_BACKENDS = ("tudat", "orekit")


def _scalar(value: Any, name: str, *, positive: bool = False) -> float:
    reject_boolean_input(value, name)
    if isinstance(value, np.ndarray) or not np.isscalar(value) or hasattr(value, "unit"):
        raise ValueError(f"{name} must be a unitless SI scalar")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    return result


def _orekit_step(value: Any) -> float:
    """Validate the optional RK4 step without widening legacy scalar inputs."""
    if isinstance(value, (bool, np.bool_)) or isinstance(value, np.ndarray) or hasattr(value, "unit") or not isinstance(value, Real):
        raise ValueError("orekit_step_s must be a unitless finite positive real scalar")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("orekit_step_s must be a unitless finite positive real scalar")
    return result


def _state(value: np.ndarray) -> np.ndarray:
    if not isinstance(value, np.ndarray) or hasattr(value, "unit"):
        raise ValueError("initial_state_si must be a unitless SI ndarray")
    reject_boolean_input(value, "initial_state_si")
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (6,) or not np.isfinite(result).all() or np.linalg.norm(result[:3]) == 0.0:
        raise ValueError("initial_state_si must be finite, nonzero-position, SI shape (6,)")
    return result


def _times(value: np.ndarray) -> np.ndarray:
    if not isinstance(value, np.ndarray) or hasattr(value, "unit"):
        raise ValueError("elapsed_seconds must be a unitless SI ndarray")
    reject_boolean_input(value, "elapsed_seconds")
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size < 2 or result[0] != 0.0 or not np.isfinite(result).all() or np.any(np.diff(result) <= 0.0):
        raise ValueError("elapsed_seconds must be a finite strictly increasing SI 1-D ndarray starting at zero")
    return result


def _backends(value: object) -> tuple[str, ...]:
    """Validate the explicit propagation backend selection.

    The default is deliberately the historical two-backend tuple.  A tuple is
    used at the public boundary so a caller cannot accidentally pass a single
    character string (``"tudat"``) and silently request an unintended subset.
    """

    if value is None:
        return _VALID_BACKENDS
    if isinstance(value, str) or not isinstance(value, (tuple, list)):
        raise ValueError("backends must be a tuple/list containing tudat and/or orekit")
    selected = tuple(value)
    if not selected or any(not isinstance(item, str) or item not in _VALID_BACKENDS for item in selected):
        raise ValueError("backends must contain unique values from ('tudat', 'orekit')")
    if len(set(selected)) != len(selected):
        raise ValueError("backends must contain unique values from ('tudat', 'orekit')")
    return selected


def _utc(value: Time, name: str = "start_epoch_utc") -> Time:
    if not isinstance(value, Time) or not value.isscalar or value.scale != "utc" or value.location is not None:
        raise ValueError(f"{name} must be a scalar geocentric/default-location-free UTC Astropy Time")
    if not np.isfinite(value.jd1) or not np.isfinite(value.jd2):
        raise ValueError(f"{name} must be finite")
    return Time(float(value.jd1), float(value.jd2), format="jd", scale="utc")


class CombinedGravity:
    """Context-managed combined model with explicit TAI/TDB conversion boundaries."""

    def __init__(
        self,
        field: GravityField,
        start_epoch_utc: Time,
        *,
        de440_path: str | Path,
        lsk_path: str | Path,
        gm_path: str | Path,
        iers_path: str | Path | None = None,
        leap_path: str | Path | None = None,
        rotation_derivative_step_s: float = 0.1,
    ) -> None:
        self.field = field
        self.start_epoch_utc = _utc(start_epoch_utc)
        self.rotation_derivative_step_s = _scalar(rotation_derivative_step_s, "rotation_derivative_step_s", positive=True)
        kwargs: dict[str, Any] = {"rotation_derivative_step_s": self.rotation_derivative_step_s}
        if iers_path is not None:
            kwargs["iers_path"] = iers_path
        if leap_path is not None:
            kwargs["leap_path"] = leap_path
        self.bridge = EarthOrientationGravity(field, self.start_epoch_utc, **kwargs)
        self.ephemeris = SolarSystemEphemeris(de440_path, lsk_path, gm_path, frames=self.bridge.astropy_frames)
        self._entered = False
        self._orekit_providers: dict[str, Any] = {}
        self._orekit_models: dict[str, Any] = {}
        # Exact keys only.  This removes duplicate native-provider evaluations
        # at one RK stage; it never interpolates or permits a skipped quality
        # gate at a distinct epoch.
        self._cspice_states: dict[tuple[str, float], np.ndarray] = {}
        self._jplephem_states: dict[tuple[str, float], np.ndarray] = {}

    def __enter__(self):
        self.ephemeris.__enter__()
        try:
            self._make_orekit_models()
            self._entered = True
            return self
        except Exception:
            self.ephemeris.close()
            self.bridge.close()
            raise

    def close(self) -> None:
        if self._entered:
            self.ephemeris.close()
            self._entered = False
        self.bridge.close()

    def __exit__(self, *_unused) -> None:
        self.close()

    def _require_entered(self) -> None:
        if not self._entered:
            raise RuntimeError("CombinedGravity must be used as a context manager")

    def utc_at_elapsed(self, elapsed_seconds: float) -> Time:
        return self.bridge.utc_at_elapsed(_scalar(elapsed_seconds, "elapsed_seconds"))

    def _tudat_state(self, body: str, elapsed_seconds: float) -> np.ndarray:
        self._require_entered()
        elapsed = _scalar(elapsed_seconds, "elapsed_seconds")
        if elapsed < 0.0:
            raise ValueError("elapsed_seconds must be nonnegative")
        # Tudat's custom-boundary domain is local TAI/SI elapsed seconds.  The
        # ephemeris boundary alone converts start UTC + TAI TimeDelta to its
        # split-JD TDB query; no local value is interpreted as J2000 seconds.
        utc = self.utc_at_elapsed(elapsed)  # preserve EOP gate even on a cache hit
        key = (body.lower(), elapsed)
        if key not in self._cspice_states:
            self._cspice_states[key] = np.asarray(self.ephemeris.state(body.lower(), utc), dtype=np.float64)
        return self._cspice_states[key].copy()

    def sun_state(self, backend: str, elapsed_seconds: object) -> np.ndarray:
        """Return the backend-native Earth-centred DE440 Sun state."""
        if backend == "tudat":
            return self._tudat_state("sun", _scalar(elapsed_seconds, "elapsed_seconds"))
        if backend == "orekit":
            elapsed = _scalar(elapsed_seconds, "elapsed_seconds")
            if elapsed < 0.0:
                raise ValueError("elapsed_seconds must be nonnegative")
            return self._orekit_reference_state("sun", elapsed)
        raise ValueError("backend must be tudat or orekit")

    def _orekit_reference_state(self, body: str, elapsed: float) -> np.ndarray:
        # Callers perform their native/Orekit date gate first.  This separate
        # UTC conversion retains the Astropy fixed-IERS gate for every call.
        utc = self.utc_at_elapsed(elapsed)
        key = (body, elapsed)
        if key not in self._jplephem_states:
            self._jplephem_states[key] = np.asarray(self.ephemeris.reference_state(body, utc), dtype=np.float64)
        return self._jplephem_states[key].copy()

    def _tudat_rotation(self, elapsed_seconds: float) -> np.ndarray:
        self._require_entered()
        return self.bridge.itrs_to_gcrs_matrix(_scalar(elapsed_seconds, "elapsed_seconds"))

    def _make_orekit_models(self) -> None:
        TimeStampedPVCoordinates = jpype.JClass("org.orekit.utils.TimeStampedPVCoordinates")
        Vector3D = jpype.JClass("org.hipparchus.geometry.euclidean.threed.Vector3D")
        ThirdBodyAttraction = jpype.JClass("org.orekit.forces.gravity.ThirdBodyAttraction")

        for lower, name in _BODY_NAMES.items():
            def get_pv(date, frame, *, target=lower):
                if not frame.equals(self.bridge.orekit.inertial_frame):
                    raise RuntimeError("Orekit third-body provider was requested outside the isolated GCRF frame")
                elapsed = float(date.durationFrom(self.bridge.orekit._epoch))
                # _date performs the same EOP quality gate used by every RK4 stage.
                self.bridge.orekit._date(elapsed)
                state = self._orekit_reference_state(target, elapsed)
                return TimeStampedPVCoordinates(
                    date,
                    Vector3D(*map(float, state[:3])),
                    Vector3D(*map(float, state[3:])),
                )

            def get_position(date, frame, *, target=lower):
                return get_pv(date, frame, target=target).getPosition()

            provider = jpype.JProxy(
                "org.orekit.utils.ExtendedPositionProvider",
                dict(getPVCoordinates=get_pv, getPosition=get_position),
            )
            self._orekit_providers[name] = provider  # retain proxies for the JVM lifetime
            self._orekit_models[name] = ThirdBodyAttraction(provider, name, _MUS[name])

    def acceleration_terms(self, positions_m: np.ndarray, elapsed_seconds: float) -> dict[str, dict[str, np.ndarray]]:
        self._require_entered()
        if not isinstance(positions_m, np.ndarray) or hasattr(positions_m, "unit"):
            raise ValueError("positions_m must be a unitless SI ndarray")
        reject_boolean_input(positions_m, "positions_m")
        positions = np.asarray(positions_m, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1:] != (3,) or not positions.shape[0] or not np.isfinite(positions).all() or np.any(np.linalg.norm(positions, axis=1) == 0.0):
            raise ValueError("positions_m must be a nonempty finite SI ndarray with shape (N, 3) and nonzero radii")
        elapsed = _scalar(elapsed_seconds, "elapsed_seconds")
        if elapsed < 0.0:
            raise ValueError("elapsed_seconds must be nonnegative")
        tudat = acceleration_terms_tudat(
            positions, elapsed, field=self.field, rotation_rate_rad_s=0.0,
            custom_rotation_matrix=self._tudat_rotation,
            rotation_derivative_step_s=self.rotation_derivative_step_s,
            third_body_states={name: (lambda epoch, body=body: self._tudat_state(body, epoch)) for name, body in (("Sun", "sun"), ("Moon", "moon"))},
            third_body_mus=_MUS,
        )
        date = self.bridge.orekit._date(elapsed)
        earth = self.bridge.orekit.acceleration_terms(positions, elapsed)["total"]
        orekit_terms: dict[str, np.ndarray] = {"earth": earth}
        for name, model in self._orekit_models.items():
            parameters = model.getParameters(date)
            vectors = [model.acceleration(self.bridge.orekit._state(np.r_[row, np.zeros(3)], date), parameters) for row in positions]
            orekit_terms[name.lower()] = np.asarray([[item.getX(), item.getY(), item.getZ()] for item in vectors], dtype=np.float64)
        orekit_terms["total"] = orekit_terms["earth"] + orekit_terms["sun"] + orekit_terms["moon"]
        if any(value.shape != positions.shape or not np.isfinite(value).all() for value in (*orekit_terms.values(), tudat["earth"], tudat["sun"], tudat["moon"], tudat["total"])):
            raise RuntimeError("combined acceleration returned an invalid SI array")
        return {
            "tudat": {key: tudat[key] for key in ("earth", "sun", "moon", "total")},
            "orekit": orekit_terms,
        }

    def propagate(
        self,
        initial_state_si: np.ndarray,
        elapsed_seconds: np.ndarray,
        *,
        step_s: float,
        orekit_step_s: float | None = None,
        state_acceleration=None,
        tudat_state_acceleration=None,
        orekit_state_acceleration=None,
        tudat_srp_settings: Mapping[str, float] | None = None,
        backends: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        self._require_entered()
        initial, times, step = _state(initial_state_si), _times(elapsed_seconds), _scalar(step_s, "step_s", positive=True)
        selected = _backends(backends)
        orekit_step = None
        if "orekit" in selected:
            orekit_step = step if orekit_step_s is None else _orekit_step(orekit_step_s)
        if state_acceleration is not None and (tudat_state_acceleration is not None or orekit_state_acceleration is not None):
            raise ValueError("state_acceleration cannot be combined with backend-specific callbacks")
        if state_acceleration is not None:
            tudat_state_acceleration = state_acceleration
            orekit_state_acceleration = state_acceleration
        for name, callback in (("tudat_state_acceleration", tudat_state_acceleration), ("orekit_state_acceleration", orekit_state_acceleration)):
            if callback is not None and not callable(callback):
                raise ValueError(f"{name} must be callable")
        result: dict[str, np.ndarray] = {}
        if "tudat" in selected:
            tudat = propagate_tudat_gravity(
                initial, times, field=self.field, rotation_rate_rad_s=0.0, degree=8, order=8, step_s=step,
                custom_rotation_matrix=self._tudat_rotation, rotation_derivative_step_s=self.rotation_derivative_step_s,
                third_body_states={name: (lambda epoch, body=body: self._tudat_state(body, epoch)) for name, body in (("Sun", "sun"), ("Moon", "moon"))},
                third_body_mus=_MUS,
                state_acceleration=tudat_state_acceleration,
                srp_settings=tudat_srp_settings,
            )
            if tudat.shape != (len(times), 6):
                raise RuntimeError("combined Tudat propagation returned invalid state shape")
            result["tudat"] = tudat
        if "orekit" in selected:
            assert orekit_step is not None
            # The RK4 preflight belongs exclusively to the Orekit path.  In
            # particular, a Tudat-only production run must not trigger its
            # EOP/JVM date gate merely because the model was initialized.
            self.bridge._preflight_rk4(times, orekit_step)
            orekit = self.bridge.orekit.propagate(
                initial, times, degree=8, order=8, step_s=orekit_step,
                extra_force_models=(self._orekit_models["Sun"], self._orekit_models["Moon"]),
                state_acceleration=orekit_state_acceleration,
            )
            if orekit.shape != (len(times), 6):
                raise RuntimeError("combined Orekit propagation returned invalid state shape")
            result["orekit"] = orekit
        return result

    def manifest(self) -> dict[str, Any]:
        self._require_entered()
        return {
            "scope": "Newtonian Earth-centred EGM96 8x8 plus Sun/Moon direct-minus-indirect third-body forces; no relativity/BCRS-to-GCRS transform",
            "tudat": "native RKF78 with local TAI/SI elapsed custom ephemerides; callback maps start UTC + TAI TimeDelta to CSPICE split-JD TDB",
            "orekit": "native RK4 with ThirdBodyAttraction; provider evaluates independent jplephem DE440 segments",
            "earth_orientation": self.bridge.manifest(),
            "ephemeris": self.ephemeris.manifest,
            "exact_epoch_cache": {
                "policy": "exact float elapsed-second keys only; no interpolation; each invocation retains native and Astropy EOP gates before lookup",
                "cspice_entries": len(self._cspice_states),
                "jplephem_entries": len(self._jplephem_states),
            },
        }
