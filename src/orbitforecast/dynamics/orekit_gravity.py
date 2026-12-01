"""Native Orekit Holmes-Featherstone acceleration and propagation backend."""

from __future__ import annotations

from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path
from typing import Any, Callable

import jpype
import numpy as np
from astropy.time import Time

from orbitforecast.dynamics.gravity_field import GravityField, _validate_truncation
from orbitforecast.infrastructure.orekit_frames import _init_project_jvm
from orbitforecast.infrastructure.numeric_validation import reject_boolean_input


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _vector_values(vector) -> np.ndarray:
    return np.asarray([vector.getX(), vector.getY(), vector.getZ()], dtype=np.float64)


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
    reject_boolean_input(step_s, "step_s")
    if hasattr(step_s, "unit"):
        raise ValueError("step_s must be a unitless SI scalar")
    step = float(step_s)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("step_s must be finite and positive")
    return initial, times, step


class OrekitGravity:
    """Independent Java gravity model in synthetic or isolated real-Earth frames."""

    def __init__(
        self,
        field: GravityField,
        rotation_rate_rad_s: float | None = None,
        *,
        frames=None,
        start_epoch_utc: Time | None = None,
    ) -> None:
        if (frames is None) != (start_epoch_utc is None):
            raise ValueError("frames and start_epoch_utc must be supplied together")
        if frames is not None and rotation_rate_rad_s is not None:
            raise ValueError("real-Earth frames do not accept a synthetic rotation rate")
        real_earth = frames is not None
        if real_earth:
            if not isinstance(start_epoch_utc, Time) or not start_epoch_utc.isscalar or start_epoch_utc.scale != "utc":
                raise ValueError("start_epoch_utc must be a scalar UTC Time")
            rate = None
        else:
            if rotation_rate_rad_s is None:
                raise ValueError("rotation_rate_rad_s is required for synthetic frames")
            reject_boolean_input(rotation_rate_rad_s, "rotation_rate_rad_s")
            if hasattr(rotation_rate_rad_s, "unit"):
                raise ValueError("rotation_rate_rad_s must be a unitless SI scalar")
            rate = float(rotation_rate_rad_s)
            if not math.isfinite(rate) or rate < 0:
                raise ValueError("rotation_rate_rad_s must be finite and nonnegative")
        self.field = field
        self.rotation_rate_rad_s = rate
        self._real_earth_frames = frames
        self._start_epoch_utc = start_epoch_utc
        _init_project_jvm()

        self._AbsoluteDate = jpype.JClass("org.orekit.time.AbsoluteDate")
        self._Vector3D = jpype.JClass("org.hipparchus.geometry.euclidean.threed.Vector3D")
        self._PVCoordinates = jpype.JClass("org.orekit.utils.PVCoordinates")
        self._CartesianOrbit = jpype.JClass("org.orekit.orbits.CartesianOrbit")
        self._SpacecraftState = jpype.JClass("org.orekit.propagation.SpacecraftState")
        self._epoch = frames.absolute_date(start_epoch_utc) if real_earth else self._AbsoluteDate.ARBITRARY_EPOCH
        if real_earth:
            self.inertial_frame = frames.frame("GCRF")
            self.body_fixed_frame = frames.frame("ITRF")
            self._models: dict[tuple[int, int], Any] = {}
            return
        Frame = jpype.JClass("org.orekit.frames.Frame")
        Transform = jpype.JClass("org.orekit.frames.Transform")
        Rotation = jpype.JClass("org.hipparchus.geometry.euclidean.threed.Rotation")
        RotationConvention = jpype.JClass(
            "org.hipparchus.geometry.euclidean.threed.RotationConvention"
        )
        axis = self._Vector3D.PLUS_K

        def transform_at(date):
            elapsed = float(date.durationFrom(self._epoch))
            rotation = Rotation(
                axis,
                rate * elapsed,
                RotationConvention.FRAME_TRANSFORM,
            )
            return Transform(date, rotation, self._Vector3D(0.0, 0.0, rate))

        def static_transform_at(date):
            return transform_at(date).toStaticTransform()

        def kinematic_transform_at(date):
            return transform_at(date)

        self._transform_provider = jpype.JProxy(
            "org.orekit.frames.TransformProvider",
            dict(
                getTransform=transform_at,
                getStaticTransform=static_transform_at,
                getKinematicTransform=kinematic_transform_at,
            ),
        )
        self.inertial_frame = Frame.getRoot()
        self.body_fixed_frame = Frame(
            self.inertial_frame,
            self._transform_provider,
            "SyntheticEarthFixed",
            False,
        )
        self._models: dict[tuple[int, int], Any] = {}

    def _date(self, elapsed_seconds: float):
        reject_boolean_input(elapsed_seconds, "elapsed_seconds")
        if hasattr(elapsed_seconds, "unit"):
            raise ValueError("elapsed_seconds must be a unitless SI scalar")
        elapsed = float(elapsed_seconds)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("elapsed_seconds must be a finite nonnegative SI scalar")
        date = self._epoch.shiftedBy(elapsed)
        if self._real_earth_frames is not None:
            self._real_earth_frames.check_eop(
                self._real_earth_frames.utc_after_tai_seconds(self._start_epoch_utc, elapsed)
            )
        return date

    def _model(self, degree: int, order: int):
        _validate_truncation(degree, order)
        key = (degree, order)
        if key not in self._models:
            GravityFieldFactory = jpype.JClass(
                "org.orekit.forces.gravity.potential.GravityFieldFactory"
            )
            TideSystem = jpype.JClass("org.orekit.forces.gravity.potential.TideSystem")
            Holmes = jpype.JClass(
                "org.orekit.forces.gravity.HolmesFeatherstoneAttractionModel"
            )
            cosine, sine = self.field.truncated(degree, order)
            matrix = jpype.JArray(jpype.JDouble, 2)
            provider = GravityFieldFactory.getNormalizedProvider(
                self.field.reference_radius_m,
                self.field.mu_m3_s2,
                TideSystem.UNKNOWN,
                matrix(cosine.tolist()),
                matrix(sine.tolist()),
            )
            self._models[key] = Holmes(self.body_fixed_frame, provider)
        return self._models[key]

    def _state(self, state_si: np.ndarray, date):
        position = self._Vector3D(*map(float, state_si[:3]))
        velocity = self._Vector3D(*map(float, state_si[3:]))
        orbit = self._CartesianOrbit(
            self._PVCoordinates(position, velocity),
            self.inertial_frame,
            date,
            self.field.mu_m3_s2,
        )
        return self._SpacecraftState(orbit)

    def _state_force_model(self, callback: Callable[[float, np.ndarray], np.ndarray]):
        """Build the narrow Python-to-native Orekit force bridge for this run."""
        if not callable(callback):
            raise ValueError("state_acceleration must be callable")
        Vector3D = self._Vector3D
        ArrayList = jpype.JClass("java.util.ArrayList")
        Stream = jpype.JClass("java.util.stream.Stream")

        def acceleration(state, _parameters):
            elapsed = float(state.getDate().durationFrom(self._epoch))
            pv = state.getPVCoordinates(self.inertial_frame)
            current = np.r_[_vector_values(pv.getPosition()), _vector_values(pv.getVelocity())]
            value = np.asarray(callback(elapsed, current), dtype=np.float64)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise RuntimeError("Orekit custom-force callback returned an invalid SI 3-vector")
            return Vector3D(*map(float, value))

        def add_contribution(*args):
            # The Java proxies do not expose their members reliably to
            # ``hasattr``.  Orekit's ForceModel contract is explicitly
            # addContribution(SpacecraftState, TimeDerivativesEquations).
            if len(args) != 2:
                raise RuntimeError("Orekit custom-force bridge received an invalid addContribution arity")
            state, adder = args
            adder.addNonKeplerianAcceleration(acceleration(state, ()))

        return jpype.JProxy(
            "org.orekit.forces.ForceModel",
            dict(
                dependsOnPositionOnly=lambda: False,
                dependsOnAttitudeRate=lambda: False,
                init=lambda *_args: None,
                acceleration=acceleration,
                addContribution=add_contribution,
                getParametersDrivers=lambda: ArrayList(),
                # JProxy cannot dispatch Orekit's default interface methods
                # through invokeSpecial, so provide empty detector streams.
                getEventDetectors=lambda: Stream.empty(),
                getFieldEventDetectors=lambda _field: Stream.empty(),
            ),
        )

    def _native_acceleration(
        self,
        positions_m: np.ndarray,
        elapsed_seconds: float,
        degree: int,
        order: int,
    ) -> np.ndarray:
        model = self._model(degree, order)
        date = self._date(elapsed_seconds)
        parameters = model.getParameters(date)
        vectors = []
        for position in positions_m:
            state = self._state(np.r_[position, np.zeros(3)], date)
            vectors.append(_vector_values(model.acceleration(state, parameters)))
        result = np.asarray(vectors, dtype=np.float64)
        if result.shape != positions_m.shape or not np.isfinite(result).all():
            raise RuntimeError("Orekit returned invalid acceleration vectors")
        return result

    def _central_acceleration(
        self, positions_m: np.ndarray, elapsed_seconds: float
    ) -> np.ndarray:
        NewtonianAttraction = jpype.JClass("org.orekit.forces.gravity.NewtonianAttraction")
        model = NewtonianAttraction(self.field.mu_m3_s2)
        date = self._date(elapsed_seconds)
        parameters = model.getParameters(date)
        vectors = []
        for position in positions_m:
            state = self._state(np.r_[position, np.zeros(3)], date)
            vectors.append(_vector_values(model.acceleration(state, parameters)))
        result = np.asarray(vectors, dtype=np.float64)
        if result.shape != positions_m.shape or not np.isfinite(result).all():
            raise RuntimeError("Orekit returned invalid central acceleration vectors")
        return result

    def acceleration_terms(
        self, positions_m: np.ndarray, elapsed_seconds: float
    ) -> dict[str, np.ndarray]:
        """Evaluate native field truncations at SI inertial positions.

        Central gravity is evaluated once by NewtonianAttraction. J2 is the
        native non-central Holmes-Featherstone 2x0 result; higher-zonal and
        nonzonal vectors are the native differences 8x0 - 2x0 and 8x8 - 8x0.
        This keeps Orekit responsible for every force evaluation while exposing
        the two subtraction-related cancellation paths explicitly.
        """
        positions = _validate_positions(positions_m)
        central = self._central_acceleration(positions, elapsed_seconds)
        degree2_zonal = self._native_acceleration(positions, elapsed_seconds, 2, 0)
        all_zonal = self._native_acceleration(positions, elapsed_seconds, 8, 0)
        harmonic = self._native_acceleration(positions, elapsed_seconds, 8, 8)
        return {
            "central": central,
            "j2": degree2_zonal,
            "higher_zonal": all_zonal - degree2_zonal,
            "nonzonal": harmonic - all_zonal,
            "total": central + harmonic,
        }

    def propagate(
        self,
        initial_state_si: np.ndarray,
        elapsed_seconds: np.ndarray,
        *,
        degree: int = 8,
        order: int = 8,
        step_s: float = 5.0,
        extra_force_models: tuple[Any, ...] = (),
        state_acceleration: Callable[[float, np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Propagate with Orekit's native fixed-step classical RK4.

        Holmes-Featherstone supplies only the non-central harmonic acceleration.
        NumericalPropagator's implicit Newtonian attraction is disabled and one
        explicit NewtonianAttraction is added, so central gravity is counted
        exactly once. Each interval ends exactly at the requested absolute
        elapsed epoch using a shortened final step.
        """
        initial, times, step = _validate_state_and_times(initial_state_si, elapsed_seconds, step_s)
        if not isinstance(extra_force_models, tuple) or any(model is None for model in extra_force_models):
            raise ValueError("extra_force_models must be a tuple of native Orekit force models")
        if state_acceleration is not None and not callable(state_acceleration):
            raise ValueError("state_acceleration must be callable")
        if state_acceleration is not None:
            extra_force_models = (*extra_force_models, self._state_force_model(state_acceleration))
        _validate_truncation(degree, order)
        NumericalPropagator = jpype.JClass(
            "org.orekit.propagation.numerical.NumericalPropagator"
        )
        ClassicalRungeKuttaIntegrator = jpype.JClass(
            "org.hipparchus.ode.nonstiff.ClassicalRungeKuttaIntegrator"
        )
        OrbitType = jpype.JClass("org.orekit.orbits.OrbitType")
        NewtonianAttraction = jpype.JClass("org.orekit.forces.gravity.NewtonianAttraction")
        central_model = NewtonianAttraction(self.field.mu_m3_s2)
        harmonic_model = self._model(degree, order)
        state = self._state(initial, self._date(0.0))
        states = [initial.copy()]
        for start, target in zip(times[:-1], times[1:]):
            integrator = ClassicalRungeKuttaIntegrator(min(step, float(target - start)))
            propagator = NumericalPropagator(integrator)
            propagator.setOrbitType(OrbitType.CARTESIAN)
            propagator.setIgnoreCentralAttraction(True)
            propagator.setInitialState(state)
            propagator.addForceModel(central_model)
            propagator.addForceModel(harmonic_model)
            for model in extra_force_models:
                propagator.addForceModel(model)
            force_models = list(propagator.getAllForceModels())
            # JPype proxies implement the Java interface but do not expose
            # getClass on their Python wrapper.  Native force models still
            # provide the two mandatory gravity class names below.
            force_names = {
                str(model.getClass().getSimpleName())
                for model in force_models
                if hasattr(model, "getClass")
            }
            if (
                len(force_models) != 2 + len(extra_force_models)
                or not {"NewtonianAttraction", "HolmesFeatherstoneAttractionModel"}.issubset(force_names)
            ):
                raise RuntimeError("Orekit force list does not contain exactly one central and one harmonic model plus requested extras")
            state = propagator.propagate(self._date(float(target)))
            if abs(float(state.getDate().durationFrom(self._date(float(target))))) > 1.0e-10:
                raise RuntimeError("Orekit final epoch does not match requested elapsed time")
            pv = state.getPVCoordinates(self.inertial_frame)
            states.append(np.r_[_vector_values(pv.getPosition()), _vector_values(pv.getVelocity())])
        result = np.asarray(states, dtype=np.float64)
        if result.shape != (len(times), 6) or not np.isfinite(result).all():
            raise RuntimeError("Orekit returned invalid propagated states")
        return result

    def manifest(self) -> dict[str, Any]:
        """Return version/JVM evidence without machine-specific absolute paths."""
        import jdk4py
        import orekit_jpype

        package_root = Path(orekit_jpype.__file__).resolve().parent
        jars = [
            {"name": path.name, "sha256": _file_sha256(path)}
            for path in sorted((package_root / "jars").glob("*.jar"))
        ]
        jvm = Path(jdk4py.JAVA_HOME).resolve() / "bin" / "server" / "jvm.dll"
        System = jpype.JClass("java.lang.System")
        return {
            "backend": "Orekit HolmesFeatherstoneAttractionModel and NumericalPropagator",
            "frames": "native GCRF/ITRF from isolated IERS_2010 context" if self._real_earth_frames is not None else "synthetic uniformly rotating frame",
            "implicit_newtonian_attraction": False,
            "explicit_central_force_count": 1,
            "versions": {
                name: version(name) for name in ("orekit-jpype", "jpype1", "jdk4py")
            },
            "java_version": str(System.getProperty("java.version")),
            "jvm_dll_sha256": _file_sha256(jvm),
            "jars": jars,
        }


def acceleration_terms_orekit(
    positions_m: np.ndarray,
    elapsed_seconds: float,
    *,
    field: GravityField,
    rotation_rate_rad_s: float,
) -> dict[str, np.ndarray]:
    """Convenience SI ndarray boundary for one Orekit acceleration batch."""
    return OrekitGravity(field, rotation_rate_rad_s).acceleration_terms(
        positions_m, elapsed_seconds
    )


def propagate_orekit_gravity(
    initial_state_si: np.ndarray,
    elapsed_seconds: np.ndarray,
    *,
    field: GravityField,
    rotation_rate_rad_s: float,
    degree: int = 8,
    order: int = 8,
    step_s: float = 5.0,
) -> np.ndarray:
    """Convenience SI ndarray boundary for one Orekit propagation."""
    return OrekitGravity(field, rotation_rate_rad_s).propagate(
        initial_state_si,
        elapsed_seconds,
        degree=degree,
        order=order,
        step_s=step_s,
    )
