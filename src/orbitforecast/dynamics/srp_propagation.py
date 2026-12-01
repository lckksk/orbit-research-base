"""Short-arc two-body propagation with a native Tudat cannonball SRP model.

The native radiation-pressure model is deliberately configured without an
occultor.  Tudat therefore evaluates the unocculted cannonball force, while a
state-aware custom acceleration adds ``(nu - 1) * a_native``.  The correction
reads the live Vehicle and Sun states on every force evaluation; it does not
use a time-only luminosity callback (whose same-time state-refresh semantics
are not part of the public interface).

All public quantities are SI and use one synthetic, Earth-centred J2000 axis.
The caller supplies the Sun state as a function of elapsed seconds from the
start of the arc.  This is an intentionally small, deterministic propagation
API, not a high-fidelity ephemeris or an orbital prediction service.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Callable, Mapping

import numpy as np

from orbitforecast.dynamics.solar_radiation_pressure import (
    EARTH_RADIUS_M,
    REFERENCE_DISTANCE_M,
    REFERENCE_PRESSURE_N_M2,
    SUN_RADIUS_M,
    eclipse_geometry,
)


MU_EARTH_M3_S2 = 3.986004418e14
SPEED_OF_LIGHT_M_S = 299_792_458.0
DEFAULT_AREA_M2 = 20.0
DEFAULT_MASS_KG = 100.0
DEFAULT_REFLECTION_COEFFICIENT = 1.2


class SrpPropagationError(ValueError):
    """Raised when a propagation input or native result is invalid."""


def _finite_real_scalar(value: object, name: str, *, positive: bool = False) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or hasattr(value, "unit")
        or isinstance(value, (str, bytes))
        or not isinstance(value, Real)
    ):
        raise SrpPropagationError(f"{name} must be a unitless real SI scalar")
    converted = float(value)
    if not math.isfinite(converted) or (positive and converted <= 0.0) or (not positive and converted < 0.0):
        qualifier = "positive" if positive else "nonnegative"
        raise SrpPropagationError(f"{name} must be finite and {qualifier}")
    return converted


def _finite_vector(value: object, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if not isinstance(value, np.ndarray) or hasattr(value, "unit"):
        raise SrpPropagationError(f"{name} must be a finite unitless ndarray with shape {shape}")
    raw = np.asarray(value, dtype=object)
    if raw.shape != shape:
        raise SrpPropagationError(f"{name} must have shape {shape}")
    if any(
        isinstance(item, (bool, np.bool_))
        or hasattr(item, "unit")
        or not isinstance(item, Real)
        for item in raw.flat
    ):
        raise SrpPropagationError(f"{name} must contain finite real non-boolean SI values")
    converted = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(converted).all():
        raise SrpPropagationError(f"{name} must be finite")
    return converted.copy()


def _validate_sun_state(value: object, name: str = "sun_state") -> np.ndarray:
    return _finite_vector(value, name, (6,))


def _unocculted_cannonball_acceleration(
    spacecraft_position_m: np.ndarray,
    sun_position_m: np.ndarray,
    *,
    mass_kg: float,
    area_m2: float,
    reflection_coefficient: float,
    reference_distance_m: float,
    reference_pressure_n_m2: float,
) -> np.ndarray:
    """Independent SI expression for the *unocculted* cannonball force.

    This expression is used only for the state-aware correction.  Tudat's
    native radiation-pressure component remains active and is returned as a
    separate dependent variable.  The expression is also useful for checking
    that the correction has exactly one stable-shadow factor.
    """
    displacement = sun_position_m - spacecraft_position_m
    distance = math.hypot(*map(float, displacement))
    if not math.isfinite(distance) or distance <= 0.0:
        raise SrpPropagationError("Sun-to-spacecraft distance must be finite and positive")
    if area_m2 == 0.0 or reflection_coefficient == 0.0:
        return np.zeros(3, dtype=np.float64)
    scale = (
        -reference_pressure_n_m2
        * (reference_distance_m / distance) ** 2
        * reflection_coefficient
        * area_m2
        / mass_kg
    )
    acceleration = np.asarray(scale * displacement / distance, dtype=np.float64)
    if not np.isfinite(acceleration).all():
        raise SrpPropagationError("unocculted cannonball acceleration is not finite")
    return acceleration


def unocculted_cannonball_acceleration(
    spacecraft_position_m: object,
    sun_position_m: object,
    *,
    mass_kg: object,
    area_m2: object,
    reflection_coefficient: object,
    reference_distance_m: object = REFERENCE_DISTANCE_M,
    reference_pressure_n_m2: object = REFERENCE_PRESSURE_N_M2,
) -> np.ndarray:
    """Return the validated analytical form of the native unocculted force.

    The combined gravity/drag adapter uses this only for the state-aware
    ``(nu - 1)`` correction.  Tudat remains responsible for the unocculted
    native force during propagation.
    """
    position = _finite_vector(spacecraft_position_m, "spacecraft_position_m", (3,))
    sun = _finite_vector(sun_position_m, "sun_position_m", (3,))
    mass = _finite_real_scalar(mass_kg, "mass_kg", positive=True)
    area = _finite_real_scalar(area_m2, "area_m2")
    coefficient = _finite_real_scalar(reflection_coefficient, "reflection_coefficient")
    reference_distance = _finite_real_scalar(reference_distance_m, "reference_distance_m", positive=True)
    reference_pressure = _finite_real_scalar(reference_pressure_n_m2, "reference_pressure_n_m2", positive=True)
    return _unocculted_cannonball_acceleration(
        position,
        sun,
        mass_kg=mass,
        area_m2=area,
        reflection_coefficient=coefficient,
        reference_distance_m=reference_distance,
        reference_pressure_n_m2=reference_pressure,
    )


def stable_shadow_correction_acceleration(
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
) -> tuple[np.ndarray, float]:
    """Return ``(nu - 1) * a_native`` and the stable illumination ratio."""
    position = _finite_vector(spacecraft_position_m, "spacecraft_position_m", (3,))
    sun = _finite_vector(sun_position_m, "sun_position_m", (3,))
    earth_radius = _finite_real_scalar(earth_radius_m, "earth_radius_m", positive=True)
    sun_radius = _finite_real_scalar(sun_radius_m, "sun_radius_m", positive=True)
    geometry = eclipse_geometry(position, sun, earth_radius_m=earth_radius, sun_radius_m=sun_radius)
    unocculted = unocculted_cannonball_acceleration(
        position,
        sun,
        mass_kg=mass_kg,
        area_m2=area_m2,
        reflection_coefficient=reflection_coefficient,
        reference_distance_m=reference_distance_m,
        reference_pressure_n_m2=reference_pressure_n_m2,
    )
    correction = np.asarray((geometry.lighting_ratio - 1.0) * unocculted, dtype=np.float64)
    if not np.isfinite(correction).all():
        raise SrpPropagationError("stable-shadow SRP correction is not finite")
    return correction, float(geometry.lighting_ratio)


@dataclass(frozen=True)
class SrpPropagationResult:
    """Detached output of :func:`propagate_srp`.

    ``srp_acceleration_m_s2`` is the sum of Tudat's native unocculted
    cannonball acceleration and the state-aware stable-shadow correction.
    ``illumination_fraction`` is evaluated from the returned state and the
    supplied Sun function at each requested output epoch.
    """

    elapsed_seconds: np.ndarray
    state_m: np.ndarray
    srp_acceleration_m_s2: np.ndarray
    native_unocculted_acceleration_m_s2: np.ndarray
    shadow_correction_m_s2: np.ndarray
    illumination_fraction: np.ndarray
    metadata: Mapping[str, object]

    @property
    def times_s(self) -> np.ndarray:
        """Alias for callers that use the shorter time field name."""
        return self.elapsed_seconds

    @property
    def states_m(self) -> np.ndarray:
        """Alias for callers that use the plural state field name."""
        return self.state_m

    @property
    def srp_acceleration(self) -> np.ndarray:
        """Alias for the SI SRP acceleration history."""
        return self.srp_acceleration_m_s2

    @property
    def illumination(self) -> np.ndarray:
        """Alias for the stable-shadow illumination history."""
        return self.illumination_fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "elapsed_seconds": self.elapsed_seconds.tolist(),
            "state_m": self.state_m.tolist(),
            "srp_acceleration_m_s2": self.srp_acceleration_m_s2.tolist(),
            "native_unocculted_acceleration_m_s2": self.native_unocculted_acceleration_m_s2.tolist(),
            "shadow_correction_m_s2": self.shadow_correction_m_s2.tolist(),
            "illumination_fraction": self.illumination_fraction.tolist(),
            "metadata": dict(self.metadata),
        }


class _StateAwareShadowCorrection:
    """Tudat custom force that reads current trial states per evaluation."""

    def __init__(
        self,
        bodies: object,
        *,
        mass_kg: float,
        area_m2: float,
        reflection_coefficient: float,
        reference_distance_m: float,
        reference_pressure_n_m2: float,
        earth_radius_m: float,
        sun_radius_m: float,
    ) -> None:
        self.bodies = bodies
        self.mass_kg = mass_kg
        self.area_m2 = area_m2
        self.reflection_coefficient = reflection_coefficient
        self.reference_distance_m = reference_distance_m
        self.reference_pressure_n_m2 = reference_pressure_n_m2
        self.earth_radius_m = earth_radius_m
        self.sun_radius_m = sun_radius_m
        self.calls = 0
        self.records: list[tuple[float, np.ndarray, np.ndarray, float]] = []

    def __call__(self, current_time: object) -> np.ndarray:
        time_seconds = float(current_time)
        vehicle = _finite_vector(
            np.asarray(self.bodies.get_body("Vehicle").state, dtype=np.float64),
            "Tudat Vehicle state",
            (6,),
        )
        sun = _finite_vector(
            np.asarray(self.bodies.get_body("Sun").state, dtype=np.float64),
            "Tudat Sun state",
            (6,),
        )
        geometry = eclipse_geometry(
            vehicle[:3],
            sun[:3],
            earth_radius_m=self.earth_radius_m,
            sun_radius_m=self.sun_radius_m,
        )
        unocculted = _unocculted_cannonball_acceleration(
            vehicle[:3],
            sun[:3],
            mass_kg=self.mass_kg,
            area_m2=self.area_m2,
            reflection_coefficient=self.reflection_coefficient,
            reference_distance_m=self.reference_distance_m,
            reference_pressure_n_m2=self.reference_pressure_n_m2,
        )
        correction = np.asarray((geometry.lighting_ratio - 1.0) * unocculted, dtype=np.float64)
        if not np.isfinite(correction).all():
            raise SrpPropagationError("state-aware SRP correction is not finite")
        self.calls += 1
        self.records.append((time_seconds, vehicle.copy(), sun.copy(), float(geometry.lighting_ratio)))
        return correction

    def summary(self) -> dict[str, object]:
        changed_state = False
        changed_same_time_state = False
        for previous, current in zip(self.records, self.records[1:]):
            if not np.array_equal(previous[1], current[1]) or not np.array_equal(previous[2], current[2]):
                changed_state = True
            if previous[0] == current[0] and (
                not np.array_equal(previous[1], current[1]) or not np.array_equal(previous[2], current[2])
            ):
                changed_same_time_state = True
        return {
            "callback": "custom_acceleration",
            "callback_calls": self.calls,
            "state_read_on_every_callback": True,
            "changed_state_between_callbacks": changed_state,
            "changed_state_at_repeated_time": changed_same_time_state,
            "time_only_luminosity_callback_used": False,
            "records_retained": self.calls,
        }


def _validate_times(elapsed_seconds: object, step_s: object) -> tuple[np.ndarray, float]:
    if not isinstance(elapsed_seconds, np.ndarray) or hasattr(elapsed_seconds, "unit"):
        raise SrpPropagationError("elapsed_seconds must be a finite unitless ndarray with shape (N,)")
    raw = np.asarray(elapsed_seconds, dtype=object)
    if raw.ndim != 1 or raw.size < 2:
        raise SrpPropagationError("elapsed_seconds must have shape (N,) with at least two epochs")
    if any(
        isinstance(item, (bool, np.bool_))
        or hasattr(item, "unit")
        or not isinstance(item, Real)
        for item in raw
    ):
        raise SrpPropagationError("elapsed_seconds must contain finite real non-boolean values")
    times = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(times).all() or times[0] != 0.0 or (np.diff(times) <= 0.0).any():
        raise SrpPropagationError("elapsed_seconds must start at zero and increase strictly")
    step = _finite_real_scalar(step_s, "step_s", positive=True)
    ratios = times / step
    if not np.allclose(ratios, np.rint(ratios), rtol=0.0, atol=2.0e-10):
        raise SrpPropagationError("each output epoch must be an integer multiple of step_s")
    return times.copy(), step


def _nearest_history_value(history: Mapping[object, object], epoch: float, name: str) -> np.ndarray:
    if not history:
        raise RuntimeError(f"Tudat returned no {name} history")
    key = min(history, key=lambda value: abs(float(value) - epoch))
    if abs(float(key) - epoch) > 2.0e-8:
        raise RuntimeError(f"Tudat {name} history has no exact requested epoch {epoch}")
    return np.asarray(history[key], dtype=np.float64).copy()


def propagate_srp(
    initial_state_m: object,
    elapsed_seconds: object,
    sun_state_function: Callable[[float], object],
    *,
    mu_m3_s2: object = MU_EARTH_M3_S2,
    earth_radius_m: object = EARTH_RADIUS_M,
    sun_radius_m: object = SUN_RADIUS_M,
    reference_distance_m: object = REFERENCE_DISTANCE_M,
    reference_pressure_n_m2: object = REFERENCE_PRESSURE_N_M2,
    reflection_coefficient: object = DEFAULT_REFLECTION_COEFFICIENT,
    area_m2: object = DEFAULT_AREA_M2,
    mass_kg: object = DEFAULT_MASS_KG,
    step_s: object = 1.0,
) -> SrpPropagationResult:
    """Propagate one Earth-centred spacecraft with two-body gravity + SRP.

    The system of bodies and the native Tudat integration are created exactly
    once for this call.  Output epochs must be integer multiples of ``step_s``
    so this API never interpolates or silently truncates a state history.
    ``sun_state_function`` receives elapsed seconds and must return a strict
    ``numpy.ndarray((6,))`` in the same Earth-centred J2000 SI frame.
    """
    initial = _finite_vector(initial_state_m, "initial_state_m", (6,))
    times, step = _validate_times(elapsed_seconds, step_s)
    if not callable(sun_state_function):
        raise SrpPropagationError("sun_state_function must be callable")
    mu = _finite_real_scalar(mu_m3_s2, "mu_m3_s2", positive=True)
    earth_radius = _finite_real_scalar(earth_radius_m, "earth_radius_m", positive=True)
    sun_radius = _finite_real_scalar(sun_radius_m, "sun_radius_m", positive=True)
    reference_distance = _finite_real_scalar(reference_distance_m, "reference_distance_m", positive=True)
    reference_pressure = _finite_real_scalar(reference_pressure_n_m2, "reference_pressure_n_m2", positive=True)
    coefficient = _finite_real_scalar(reflection_coefficient, "reflection_coefficient")
    area = _finite_real_scalar(area_m2, "area_m2")
    mass = _finite_real_scalar(mass_kg, "mass_kg", positive=True)
    duration = float(times[-1])

    if math.hypot(*map(float, initial[:3])) <= earth_radius:
        raise SrpPropagationError("initial_state_m position must be strictly outside Earth")

    # Validate t=0 before touching Tudat.  The wrapper repeats this validation
    # for every ephemeris query, so malformed/invalid callback output cannot be
    # converted implicitly by a pybind11 boundary.
    first_sun = _validate_sun_state(sun_state_function(0.0), "sun_state_function(0)")

    from tudatpy import constants
    from tudatpy import dynamics
    from tudatpy.dynamics import environment_setup, propagation_setup

    speed_of_light = float(constants.SPEED_OF_LIGHT)
    if speed_of_light != SPEED_OF_LIGHT_M_S:
        raise RuntimeError("Tudat speed of light differs from the frozen SI constant")

    def sun_state(elapsed: object) -> np.ndarray:
        epoch = float(elapsed)
        if not math.isfinite(epoch) or epoch < -2.0e-8 or epoch > duration + 2.0e-8:
            raise SrpPropagationError(f"Tudat requested Sun state outside [0, {duration}] seconds")
        return _validate_sun_state(sun_state_function(epoch), f"sun_state_function({epoch})")

    settings = environment_setup.BodyListSettings("Earth", "J2000")
    settings.add_empty_settings("Earth")
    settings.add_empty_settings("Sun")
    settings.add_empty_settings("Vehicle")
    earth = settings.get("Earth")
    earth.ephemeris_settings = environment_setup.ephemeris.constant(
        np.zeros(6, dtype=np.float64), "SSB", "J2000"
    )
    earth.gravity_field_settings = environment_setup.gravity_field.central(mu)
    sun = settings.get("Sun")
    sun.ephemeris_settings = environment_setup.ephemeris.custom_ephemeris(sun_state, "Earth", "J2000")
    sun.shape_settings = environment_setup.shape.spherical(sun_radius)
    sun.radiation_source_settings = environment_setup.radiation_pressure.isotropic_radiation_source(
        environment_setup.radiation_pressure.irradiance_based_constant_luminosity(
            reference_pressure * speed_of_light,
            reference_distance,
        )
    )
    bodies = environment_setup.create_system_of_bodies(settings)
    bodies.create_empty_body("Vehicle")
    bodies.get_body("Vehicle").mass = mass

    # Native SRP has no occultor by design.  The correction below is a
    # state-aware stable-shadow multiplier, not a second native SRP source.
    environment_setup.add_radiation_pressure_target_model(
        bodies,
        "Vehicle",
        environment_setup.radiation_pressure.cannonball_radiation_target(area, coefficient, {}),
    )
    correction = _StateAwareShadowCorrection(
        bodies,
        mass_kg=mass,
        area_m2=area,
        reflection_coefficient=coefficient,
        reference_distance_m=reference_distance,
        reference_pressure_n_m2=reference_pressure,
        earth_radius_m=earth_radius,
        sun_radius_m=sun_radius,
    )
    models = propagation_setup.create_acceleration_models(
        bodies,
        {
            "Vehicle": {
                "Earth": [
                    propagation_setup.acceleration.point_mass_gravity(),
                    propagation_setup.acceleration.custom_acceleration(correction),
                ],
                "Sun": [propagation_setup.acceleration.radiation_pressure()],
            }
        },
        ["Vehicle"],
        ["Earth"],
    )
    output_variables = [
        propagation_setup.dependent_variable.single_acceleration(
            propagation_setup.acceleration.radiation_pressure_type,
            "Vehicle",
            "Sun",
        ),
        propagation_setup.dependent_variable.single_acceleration(
            propagation_setup.acceleration.custom_acceleration_type,
            "Vehicle",
            "Earth",
        ),
    ]
    integrator = propagation_setup.integrator.runge_kutta_fixed_step(
        step,
        propagation_setup.integrator.CoefficientSets.rk_4,
    )
    termination = propagation_setup.propagator.time_termination(
        duration,
        terminate_exactly_on_final_condition=True,
    )
    propagator = propagation_setup.propagator.translational(
        ["Earth"],
        models,
        ["Vehicle"],
        initial,
        0.0,
        integrator,
        termination,
        output_variables=output_variables,
    )
    simulator = dynamics.simulator.create_dynamics_simulator(bodies, propagator)
    if not simulator.integration_completed_successfully:
        raise RuntimeError("Tudat SRP propagation did not complete successfully")

    state_history = simulator.state_history
    dependent_history = simulator.dependent_variable_history
    states = np.asarray([_nearest_history_value(state_history, float(time), "state") for time in times])
    dependent = np.asarray(
        [_nearest_history_value(dependent_history, float(time), "dependent-variable") for time in times],
        dtype=np.float64,
    )
    if dependent.ndim != 2 or dependent.shape[1] != 6:
        raise RuntimeError(f"unexpected Tudat SRP dependent-variable shape {dependent.shape}")
    native = dependent[:, :3]
    correction_values = dependent[:, 3:]
    srp = native + correction_values
    illumination = np.empty(times.size, dtype=np.float64)
    for index, (time, state) in enumerate(zip(times, states)):
        sun_at_time = sun_state(float(time))
        geometry = eclipse_geometry(
            state[:3],
            sun_at_time[:3],
            earth_radius_m=earth_radius,
            sun_radius_m=sun_radius,
        )
        illumination[index] = geometry.lighting_ratio
    if (
        states.shape != (times.size, 6)
        or not np.isfinite(states).all()
        or not np.isfinite(srp).all()
        or not np.isfinite(illumination).all()
        or (np.linalg.norm(states[:, :3], axis=1) <= earth_radius).any()
    ):
        raise RuntimeError("Tudat SRP propagation returned invalid or subterranean output")

    # The arrays are detached and immutable; callers needing mutable values can
    # explicitly copy them.  This prevents accidental mutation of evidence.
    for array in (times, states, srp, native, correction_values, illumination):
        array.setflags(write=False)
    metadata: dict[str, object] = {
        "schema_version": "task-20260911-027-v2-srp-propagation-1",
        "backend": "tudatpy",
        "tudatpy_version": "1.0.0",
        "integrator": "runge_kutta_fixed_step_rk4",
        "step_s": step,
        "arc_seconds": duration,
        "reference_frame": "Earth-centred J2000 fixed inertial axis",
        "time_reference": "elapsed seconds from arc start",
        "units": "SI (m, s, kg, N, W)",
        "mu_m3_s2": mu,
        "earth_radius_m": earth_radius,
        "sun_radius_m": sun_radius,
        "reference_distance_m": reference_distance,
        "reference_pressure_n_m2": reference_pressure,
        "speed_of_light_m_s": speed_of_light,
        "area_m2": area,
        "mass_kg": mass,
        "reflection_coefficient": coefficient,
        "native_model": "radiation_pressure + cannonball_radiation_target",
        "native_occultor_map": {},
        "shadow_model": "stable uniform apparent-disc eclipse geometry",
        "srp_combination": "native_unocculted + (nu - 1) * same_unocculted_cannonball",
        "state_update_method": "custom_acceleration reads live Vehicle/Sun states per force evaluation",
        "state_update_evidence": correction.summary(),
        "sun_input": "validated custom ephemeris in Earth/J2000 frame",
        "boundary_conditions": {
            "spacecraft_outside_earth": True,
            "sun_outside_spacecraft": True,
            "earth_on_sun_near_side": True,
            "output_epochs_integer_step_multiple": True,
            "native_occultation_disabled": True,
        },
        "initial_sun_state_m": first_sun.tolist(),
    }
    return SrpPropagationResult(times, states, srp, native, correction_values, illumination, metadata)


propagate_two_body_srp = propagate_srp
propagate_srp_short_arc = propagate_srp


__all__ = [
    "MU_EARTH_M3_S2",
    "SPEED_OF_LIGHT_M_S",
    "DEFAULT_AREA_M2",
    "DEFAULT_MASS_KG",
    "DEFAULT_REFLECTION_COEFFICIENT",
    "SrpPropagationError",
    "SrpPropagationResult",
    "unocculted_cannonball_acceleration",
    "stable_shadow_correction_acceleration",
    "propagate_srp",
    "propagate_two_body_srp",
    "propagate_srp_short_arc",
]
