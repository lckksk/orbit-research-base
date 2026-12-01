"""Native Tudat spherical-harmonic acceleration and propagation backend."""

from __future__ import annotations

import math
from numbers import Real
from typing import Callable, Iterable, Mapping

import numpy as np
from tudatpy import constants, dynamics
from tudatpy.dynamics import environment_setup, propagation_setup

from orbitforecast.dynamics.gravity_field import GravityField, _validate_truncation
from orbitforecast.infrastructure.numeric_validation import reject_boolean_input


_TERM_GROUPS = {
    "central": [(0, 0)],
    "j2": [(2, 0)],
    "higher_zonal": [(degree, 0) for degree in range(3, 9)],
    "nonzonal": [
        (degree, order)
        for degree in range(2, 9)
        for order in range(1, degree + 1)
    ],
}
_ALL_TERMS = [
    (degree, order)
    for degree in range(9)
    for order in range(degree + 1)
]


def _validate_public_scalar(value, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    """Reject non-scalar public values before any native conversion or cache key."""
    reject_boolean_input(value, name)
    if isinstance(value, np.ndarray) or hasattr(value, "unit") or not isinstance(value, Real):
        raise ValueError(f"{name} must be a unitless SI scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or (positive and scalar <= 0.0) or (nonnegative and scalar < 0.0):
        qualifier = "positive" if positive else "nonnegative" if nonnegative else "finite"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return scalar


def _validate_third_body_settings(
    third_body_states: Mapping[str, Callable[[float], np.ndarray]] | None,
    third_body_mus: Mapping[str, float] | None,
) -> tuple[Mapping[str, Callable[[float], np.ndarray]] | None, Mapping[str, float] | None]:
    if third_body_states is None:
        if third_body_mus is not None:
            raise ValueError("third_body_mus requires third_body_states")
        return None, None
    if not isinstance(third_body_states, Mapping) or not isinstance(third_body_mus, Mapping):
        raise ValueError("third-body settings require Sun/Moon mappings")
    if set(third_body_states) != {"Sun", "Moon"} or set(third_body_mus) != {"Sun", "Moon"}:
        raise ValueError("third-body settings require exactly Sun/Moon states and gravitational parameters")
    if not all(callable(third_body_states[name]) for name in ("Sun", "Moon")):
        raise ValueError("third_body_states values must be callable")
    return third_body_states, {
        name: _validate_public_scalar(third_body_mus[name], f"third_body_mus[{name}]", positive=True)
        for name in ("Sun", "Moon")
    }


def _validate_srp_settings(settings: Mapping[str, float] | None) -> dict[str, float] | None:
    """Validate optional native cannonball-SRP construction settings."""
    if settings is None:
        return None
    required = {
        "mass_kg",
        "area_m2",
        "reflection_coefficient",
        "reference_distance_m",
        "reference_pressure_n_m2",
        "sun_radius_m",
    }
    if not isinstance(settings, Mapping) or set(settings) != required:
        raise ValueError("srp_settings must contain exactly the native SRP parameter keys")
    positive = {"mass_kg", "reference_distance_m", "reference_pressure_n_m2", "sun_radius_m"}
    result: dict[str, float] = {}
    for name in required:
        result[name] = _validate_public_scalar(settings[name], f"srp_settings[{name}]", positive=name in positive)
    if result["area_m2"] < 0.0 or result["reflection_coefficient"] < 0.0:
        raise ValueError("srp_settings area_m2 and reflection_coefficient must be nonnegative")
    return result


def _validate_rotation_rate(rotation_rate_rad_s: float) -> float:
    return _validate_public_scalar(rotation_rate_rad_s, "rotation_rate_rad_s", nonnegative=True)


def _validate_positions(positions_m: np.ndarray) -> np.ndarray:
    if not isinstance(positions_m, np.ndarray) or hasattr(positions_m, "unit"):
        raise ValueError("positions_m must be a unitless SI ndarray")
    reject_boolean_input(positions_m, "positions_m")
    positions = np.asarray(positions_m, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1:] != (3,):
        raise ValueError("positions_m must be an SI ndarray with shape (N, 3)")
    if not positions.shape[0] or not np.isfinite(positions).all():
        raise ValueError("positions_m must be nonempty and finite")
    if np.any(np.linalg.norm(positions, axis=1) == 0):
        raise ValueError("positions_m must not contain a zero radius")
    return positions


def _validate_state_and_times(
    initial_state_si: np.ndarray,
    elapsed_seconds: np.ndarray,
    step_s: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    if not isinstance(initial_state_si, np.ndarray) or hasattr(initial_state_si, "unit"):
        raise ValueError("initial_state_si must be a unitless SI ndarray")
    if not isinstance(elapsed_seconds, np.ndarray) or hasattr(elapsed_seconds, "unit"):
        raise ValueError("elapsed_seconds must be a unitless SI ndarray")
    reject_boolean_input(initial_state_si, "initial_state_si")
    reject_boolean_input(elapsed_seconds, "elapsed_seconds")
    initial = np.asarray(initial_state_si, dtype=np.float64)
    times = np.asarray(elapsed_seconds, dtype=np.float64)
    if initial.shape != (6,) or not np.isfinite(initial).all():
        raise ValueError("initial_state_si must be a finite SI ndarray with shape (6,)")
    if np.linalg.norm(initial[:3]) == 0:
        raise ValueError("initial_state_si must have nonzero position")
    if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all():
        raise ValueError("elapsed_seconds must be a finite 1-D ndarray with at least two values")
    if times[0] != 0.0 or np.any(np.diff(times) <= 0):
        raise ValueError("elapsed_seconds must start at zero and increase strictly")
    step = _validate_public_scalar(step_s, "step_s", positive=True)
    return initial, times, step


def _body_settings(
    vehicle_names: Iterable[str],
    field: GravityField,
    rotation_rate_rad_s: float,
    degree: int,
    order: int,
    *,
    custom_rotation_matrix: Callable[[float], np.ndarray] | None = None,
    rotation_derivative_step_s: float = 0.1,
    third_body_states: Mapping[str, Callable[[float], np.ndarray]] | None = None,
    third_body_mus: Mapping[str, float] | None = None,
    srp_settings: Mapping[str, float] | None = None,
):
    global_frame = "GCRS" if custom_rotation_matrix is not None else "J2000"
    settings = environment_setup.BodyListSettings("Earth", global_frame)
    settings.add_empty_settings("Earth")
    for name in vehicle_names:
        settings.add_empty_settings(name)
    if third_body_states is not None:
        for name in ("Sun", "Moon"):
            settings.add_empty_settings(name)
            settings.get(name).ephemeris_settings = environment_setup.ephemeris.custom_ephemeris(
                third_body_states[name], "SSB", global_frame
            )
            settings.get(name).gravity_field_settings = environment_setup.gravity_field.central(
                float(third_body_mus[name])
            )
    if srp_settings is not None:
        if third_body_states is None or "Sun" not in third_body_states:
            raise ValueError("native SRP requires a Sun third-body state")
        sun = settings.get("Sun")
        sun.shape_settings = environment_setup.shape.spherical(float(srp_settings["sun_radius_m"]))
        sun.radiation_source_settings = environment_setup.radiation_pressure.isotropic_radiation_source(
            environment_setup.radiation_pressure.irradiance_based_constant_luminosity(
                float(srp_settings["reference_pressure_n_m2"]) * float(constants.SPEED_OF_LIGHT),
                float(srp_settings["reference_distance_m"]),
            )
        )
    earth = settings.get("Earth")
    earth.ephemeris_settings = environment_setup.ephemeris.constant(
        np.zeros(6, dtype=np.float64), "SSB", global_frame
    )
    if custom_rotation_matrix is None:
        earth.rotation_model_settings = environment_setup.rotation_model.simple(
            "J2000", "SyntheticEarthFixed", np.eye(3, dtype=np.float64), 0.0,
            rotation_rate_rad_s,
        )
        fixed_frame = "SyntheticEarthFixed"
    else:
        rotation_derivative_step_s = _validate_public_scalar(
            rotation_derivative_step_s, "rotation_derivative_step_s", positive=True
        )
        earth.rotation_model_settings = environment_setup.rotation_model.custom_rotation_model(
            "GCRS", "ITRS", custom_rotation_matrix, float(rotation_derivative_step_s)
        )
        fixed_frame = "ITRS"
    cosine, sine = field.truncated(degree, order)
    earth.gravity_field_settings = environment_setup.gravity_field.spherical_harmonic(
        field.mu_m3_s2,
        field.reference_radius_m,
        cosine,
        sine,
        fixed_frame,
    )
    return settings


def _acceleration_models(
    bodies,
    vehicle_names: list[str],
    degree: int,
    order: int,
    *,
    third_bodies: bool = False,
    state_acceleration: Callable[[float, np.ndarray], np.ndarray] | None = None,
    native_srp: bool = False,
):
    settings = {
        name: {
            "Earth": [
                propagation_setup.acceleration.spherical_harmonic_gravity(degree, order)
            ]
        }
        for name in vehicle_names
    }
    if third_bodies:
        for name in vehicle_names:
            settings[name]["Sun"] = [propagation_setup.acceleration.point_mass_gravity()]
            settings[name]["Moon"] = [propagation_setup.acceleration.point_mass_gravity()]
    if native_srp:
        if not third_bodies:
            raise ValueError("native SRP requires Sun/Moon third-body settings")
        for name in vehicle_names:
            settings[name]["Sun"].append(propagation_setup.acceleration.radiation_pressure())
    if state_acceleration is not None:
        for name in vehicle_names:
            def custom_acceleration(elapsed, *, target=name):
                state = np.asarray(bodies.get(target).state, dtype=np.float64)
                if state.shape != (6,) or not np.isfinite(state).all():
                    raise RuntimeError("Tudat custom-force state is invalid")
                value = np.asarray(state_acceleration(float(elapsed), state.copy()), dtype=np.float64)
                if value.shape != (3,) or not np.isfinite(value).all():
                    raise RuntimeError("Tudat custom-force callback returned an invalid SI 3-vector")
                return value
            settings[name]["Earth"].append(
                propagation_setup.acceleration.custom_acceleration(custom_acceleration)
            )
    return propagation_setup.create_acceleration_models(
        bodies,
        settings,
        vehicle_names,
        ["Earth"] * len(vehicle_names),
    )


def acceleration_terms_tudat(
    positions_m: np.ndarray,
    elapsed_seconds: float,
    *,
    field: GravityField,
    rotation_rate_rad_s: float,
    custom_rotation_matrix: Callable[[float], np.ndarray] | None = None,
    rotation_derivative_step_s: float = 0.1,
    third_body_states: Mapping[str, Callable[[float], np.ndarray]] | None = None,
    third_body_mus: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate native 8x8 Tudat terms at SI inertial positions.

    ``positions_m`` has shape ``(N, 3)`` and ``elapsed_seconds`` is a scalar
    SI offset from the synthetic frames' common origin. Returned vectors are
    inertial accelerations in m/s^2 with shape ``(N, 3)``.
    """
    positions = _validate_positions(positions_m)
    epoch = _validate_public_scalar(elapsed_seconds, "elapsed_seconds", nonnegative=True)
    rate = _validate_rotation_rate(rotation_rate_rad_s)
    rotation_derivative_step_s = _validate_public_scalar(
        rotation_derivative_step_s, "rotation_derivative_step_s", positive=True
    )
    if custom_rotation_matrix is not None and not callable(custom_rotation_matrix):
        raise ValueError("custom_rotation_matrix must be callable")
    third_body_states, third_body_mus = _validate_third_body_settings(third_body_states, third_body_mus)
    names = [f"Probe{index:02d}" for index in range(len(positions))]
    third_bodies = third_body_states is not None
    settings = _body_settings(names, field, rate, 8, 8, custom_rotation_matrix=custom_rotation_matrix, rotation_derivative_step_s=rotation_derivative_step_s, third_body_states=third_body_states, third_body_mus=third_body_mus)
    bodies = environment_setup.create_system_of_bodies(settings)
    models = _acceleration_models(bodies, names, 8, 8, third_bodies=third_bodies)
    output_variables = []
    for name in names:
        output_variables.extend(
            [
                propagation_setup.dependent_variable.spherical_harmonic_terms_acceleration(
                    name, "Earth", _ALL_TERMS
                ),
                propagation_setup.dependent_variable.total_acceleration(name),
            ]
        )
        if third_bodies:
            for body in ("Sun", "Moon"):
                output_variables.append(
                    propagation_setup.dependent_variable.single_acceleration(
                        propagation_setup.acceleration.point_mass_gravity_type, name, body
                    )
                )
    integrator = propagation_setup.integrator.runge_kutta_fixed_step(
        1.0e-3,
        propagation_setup.integrator.CoefficientSets.rkf_78,
        order_to_use=propagation_setup.integrator.OrderToIntegrate.higher,
    )
    termination = propagation_setup.propagator.time_termination(
        epoch + 1.0e-3, terminate_exactly_on_final_condition=True
    )
    initial_states = np.column_stack((positions, np.zeros_like(positions))).reshape(-1)
    propagator = propagation_setup.propagator.translational(
        ["Earth"] * len(names),
        models,
        names,
        initial_states,
        epoch,
        integrator,
        termination,
        output_variables=output_variables,
    )
    simulator = dynamics.simulator.create_dynamics_simulator(bodies, propagator)
    if not simulator.integration_completed_successfully:
        raise RuntimeError("Tudat acceleration evaluation failed")
    history = simulator.dependent_variable_history
    initial_epoch = min(history, key=lambda value: abs(value - epoch))
    if abs(initial_epoch - epoch) > 1.0e-10:
        raise RuntimeError("Tudat acceleration epoch does not match the requested elapsed time")
    flat = np.asarray(history[initial_epoch], dtype=np.float64)
    per_vehicle = len(_ALL_TERMS) * 3 + 3 + (6 if third_bodies else 0)
    if flat.shape != (per_vehicle * len(names),):
        raise RuntimeError("unexpected Tudat dependent-variable layout")
    term_index = {term: index for index, term in enumerate(_ALL_TERMS)}
    result = {name: [] for name in (*_TERM_GROUPS, "total")}
    if third_bodies:
        result.update({"earth": [], "sun": [], "moon": []})
    for vehicle_index in range(len(names)):
        start = vehicle_index * per_vehicle
        terms = flat[start : start + len(_ALL_TERMS) * 3].reshape((-1, 3))
        earth_total = sum((terms[term_index[item]] for item in _ALL_TERMS), np.zeros(3))
        total = flat[start + len(_ALL_TERMS) * 3 : start + len(_ALL_TERMS) * 3 + 3]
        for group, members in _TERM_GROUPS.items():
            result[group].append(sum((terms[term_index[item]] for item in members), np.zeros(3)))
        result["total"].append(total)
        if third_bodies:
            extras = flat[start + len(_ALL_TERMS) * 3 + 3 : start + per_vehicle].reshape((2, 3))
            result["earth"].append(earth_total)
            result["sun"].append(extras[0])
            result["moon"].append(extras[1])
    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in result.items()}
    if any(value.shape != positions.shape or not np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("Tudat returned invalid acceleration vectors")
    return arrays


def propagate_tudat_gravity(
    initial_state_si: np.ndarray,
    elapsed_seconds: np.ndarray,
    *,
    field: GravityField,
    rotation_rate_rad_s: float,
    degree: int = 8,
    order: int = 8,
    step_s: float = 5.0,
    custom_rotation_matrix: Callable[[float], np.ndarray] | None = None,
    rotation_derivative_step_s: float = 0.1,
    third_body_states: Mapping[str, Callable[[float], np.ndarray]] | None = None,
    third_body_mus: Mapping[str, float] | None = None,
    state_acceleration: Callable[[float, np.ndarray], np.ndarray] | None = None,
    srp_settings: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Propagate with Tudat RKF78 and exact sample endpoints.

    Each requested interval ends with Tudat's exact shortened final step. The
    integrator is restarted from that endpoint, but both the new start epoch and
    the synthetic body's rotation retain the global ``elapsed_seconds`` value.
    """
    initial, times, step = _validate_state_and_times(initial_state_si, elapsed_seconds, step_s)
    _validate_truncation(degree, order)
    rate = _validate_rotation_rate(rotation_rate_rad_s)
    rotation_derivative_step_s = _validate_public_scalar(
        rotation_derivative_step_s, "rotation_derivative_step_s", positive=True
    )
    if custom_rotation_matrix is not None and not callable(custom_rotation_matrix):
        raise ValueError("custom_rotation_matrix must be callable")
    if state_acceleration is not None and not callable(state_acceleration):
        raise ValueError("state_acceleration must be callable")
    validated_srp = _validate_srp_settings(srp_settings)
    third_body_states, third_body_mus = _validate_third_body_settings(third_body_states, third_body_mus)
    names = ["Vehicle"]
    third_bodies = third_body_states is not None
    settings = _body_settings(names, field, rate, degree, order, custom_rotation_matrix=custom_rotation_matrix, rotation_derivative_step_s=rotation_derivative_step_s, third_body_states=third_body_states, third_body_mus=third_body_mus, srp_settings=validated_srp)
    bodies = environment_setup.create_system_of_bodies(settings)
    if validated_srp is not None:
        bodies.get_body("Vehicle").mass = validated_srp["mass_kg"]
        environment_setup.add_radiation_pressure_target_model(
            bodies,
            "Vehicle",
            environment_setup.radiation_pressure.cannonball_radiation_target(
                validated_srp["area_m2"], validated_srp["reflection_coefficient"], {}
            ),
        )
    models = _acceleration_models(
        bodies, names, degree, order, third_bodies=third_bodies,
        state_acceleration=state_acceleration,
        native_srp=validated_srp is not None,
    )
    states = [initial.copy()]
    for start, target in zip(times[:-1], times[1:]):
        integrator = propagation_setup.integrator.runge_kutta_fixed_step(
            min(step, float(target - start)),
            propagation_setup.integrator.CoefficientSets.rkf_78,
            order_to_use=propagation_setup.integrator.OrderToIntegrate.higher,
        )
        termination = propagation_setup.propagator.time_termination(
            float(target), terminate_exactly_on_final_condition=True
        )
        propagator = propagation_setup.propagator.translational(
            ["Earth"],
            models,
            names,
            states[-1],
            float(start),
            integrator,
            termination,
        )
        simulator = dynamics.simulator.create_dynamics_simulator(bodies, propagator)
        if not simulator.integration_completed_successfully:
            raise RuntimeError("Tudat gravity propagation failed")
        history = simulator.state_history
        final_epoch = max(history)
        if abs(final_epoch - target) > 1.0e-8:
            raise RuntimeError(f"Tudat final epoch mismatch: {final_epoch} != {target}")
        states.append(np.asarray(history[final_epoch], dtype=np.float64))
    result = np.asarray(states, dtype=np.float64)
    if result.shape != (len(times), 6) or not np.isfinite(result).all():
        raise RuntimeError("Tudat returned invalid propagated states")
    return result
