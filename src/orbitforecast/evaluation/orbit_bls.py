"""Nonlinear batch least-squares orbit estimation.

The public estimator in this module is intentionally a small composition layer:
the caller supplies a propagation callback, while this module owns strict
observation validation, covariance whitening, and SciPy's nonlinear solve.
Times are elapsed TAI-offset seconds and states/positions are SI GCRS values.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable

import numpy as np
from scipy.optimize import least_squares

from orbitforecast.evaluation.batch_least_squares import batch_linear_estimate


_OBSERVATION_KEYS = frozenset(
    {
        "times",
        "values",
        "available",
        "epoch_tai_jd",
        "frame",
        "center",
        "position_unit",
        "time_unit",
    }
)


class _CallbackOutputError(ValueError):
    """Internal marker for a callback result that violates its interface."""


class _CallbackExecutionError(RuntimeError):
    """Internal marker for an exception raised while executing a callback."""


def _array_copy(value, name: str, *, allow_nan: bool = False) -> np.ndarray:
    """Return a private float64 copy of an ordinary numeric ndarray."""

    if type(value) is not np.ndarray:
        raise ValueError(f"{name} must be an ordinary numpy.ndarray")
    if value.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have an integer or floating dtype")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.array(value, dtype=np.float64, copy=True)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} cannot be represented as finite float64") from exc
    if allow_nan:
        if np.isinf(result).any():
            raise ValueError(f"{name} must not contain infinities")
    elif not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _validate_epoch(value) -> tuple[float, float]:
    if type(value) is not tuple or len(value) != 2:
        raise ValueError("epoch_tai_jd must be a length-2 tuple")
    converted: list[float] = []
    for item in value:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Real):
            raise ValueError("epoch_tai_jd entries must be finite real numbers")
        try:
            converted_item = float(item)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("epoch_tai_jd entries must be representable as float64") from exc
        if not np.isfinite(converted_item):
            raise ValueError("epoch_tai_jd entries must be finite")
        converted.append(converted_item)
    return converted[0], converted[1]


def _validate_observations(observations) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    if type(observations) is not dict:
        raise ValueError("observations must be the plain 040 observations dictionary")
    if frozenset(observations) != _OBSERVATION_KEYS:
        raise ValueError("observations must contain exactly the eight 040 keys")

    times = _array_copy(observations["times"], "observations.times")
    values = _array_copy(observations["values"], "observations.values", allow_nan=True)
    if type(observations["available"]) is not np.ndarray or observations["available"].dtype.kind != "b":
        raise ValueError("observations.available must be an ordinary bool numpy.ndarray")
    available = np.array(observations["available"], dtype=bool, copy=True)
    epoch = _validate_epoch(observations["epoch_tai_jd"])

    if observations["frame"] != "GCRS":
        raise ValueError("observations.frame must be 'GCRS'")
    if observations["center"] != "Earth":
        raise ValueError("observations.center must be 'Earth'")
    if observations["position_unit"] != "m":
        raise ValueError("observations.position_unit must be 'm'")
    if observations["time_unit"] != "s (TAI offset)":
        raise ValueError("observations.time_unit must be 's (TAI offset)'")

    if times.ndim != 1 or times.size == 0:
        raise ValueError("observations.times must have non-empty shape (N,)")
    n = times.size
    if values.shape != (n, 3):
        raise ValueError("observations.values must have shape (N, 3)")
    if available.shape != (n,):
        raise ValueError("observations.available must have shape (N,)")
    if np.any(times < 0.0) or (n > 1 and not np.all(np.diff(times) > 0.0)):
        raise ValueError("observations.times must be non-negative and strictly increasing")

    # Missing rows must be wholly NaN; no infinity or partial NaN is accepted.
    missing = ~available
    if np.any(np.isinf(values)):
        raise ValueError("observations.values must not contain infinities")
    if np.any(np.isnan(values[available])):
        raise ValueError("available observation rows must be finite")
    if np.any(~np.isnan(values[missing])):
        raise ValueError("missing observation rows must be all NaN")
    if int(np.count_nonzero(available)) < 2:
        raise ValueError("at least two available observation times are required")

    return times, values, available, epoch


def _validate_covariance(measurement_covariance, rows: int) -> tuple[np.ndarray, np.ndarray]:
    covariance = _array_copy(measurement_covariance, "measurement_covariance")
    if covariance.shape != (rows, rows):
        raise ValueError(f"measurement_covariance must have shape ({rows}, {rows})")

    with np.errstate(over="ignore", invalid="ignore"):
        maximum = float(np.max(np.abs(covariance)))
        symmetry_error = float(np.max(np.abs(covariance - covariance.T)))
    if not np.isfinite(maximum) or not np.isfinite(symmetry_error):
        raise ValueError("measurement_covariance symmetry check is non-finite")
    if symmetry_error > 1.0e-12 * maximum:
        raise ValueError("measurement_covariance must be symmetric within tolerance")
    symmetric = (covariance + covariance.T) * 0.5
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            cholesky = np.linalg.cholesky(symmetric)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
        raise ValueError("measurement_covariance must be strictly SPD") from exc
    if not np.isfinite(cholesky).all():
        raise ValueError("measurement_covariance factorization is non-finite")
    return np.array(symmetric, dtype=np.float64, copy=True), np.array(cholesky, dtype=np.float64, copy=True)


def _validate_state(value, name: str) -> np.ndarray:
    result = _array_copy(value, name)
    if result.shape != (6,):
        raise ValueError(f"{name} must have shape (6,)")
    return result


def _validate_callback_output(output, rows: int) -> np.ndarray:
    if type(output) is not np.ndarray or output.dtype.kind not in "iuf":
        raise _CallbackOutputError("predict_positions must return an ordinary real numeric ndarray")
    if output.shape != (rows, 3):
        raise _CallbackOutputError(f"predict_positions must return shape ({rows}, 3)")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.array(output, dtype=np.float64, copy=True)
    except (OverflowError, TypeError, ValueError) as exc:
        raise _CallbackOutputError("predict_positions output cannot be represented as float64") from exc
    if not np.isfinite(result).all():
        raise _CallbackOutputError("predict_positions output must be finite")
    return result


def _invoke_predictor(predict_positions: Callable, state: np.ndarray, times: np.ndarray) -> np.ndarray:
    # Fresh arrays on every call ensure a callback cannot mutate caller-owned
    # state or the selected-time view, and expose no truth or diagnostics.
    state_argument = np.array(state, dtype=np.float64, copy=True)
    times_argument = np.array(times, dtype=np.float64, copy=True)
    try:
        output = predict_positions(state_argument, times_argument)
    except _CallbackOutputError:
        raise
    except Exception as exc:
        raise _CallbackExecutionError("predict_positions raised an exception") from exc
    return _validate_callback_output(output, times.size)


def fit_orbit_bls(
    observations,
    initial_state,
    measurement_covariance,
    state_scale,
    predict_positions,
    *,
    max_nfev: int = 100,
):
    """Fit a six-dimensional orbit state with callback-driven BLS.

    ``predict_positions`` is called as ``predict_positions(x0, selected_times)``
    in SI units.  It must propagate from the observation epoch rather than
    resetting time at the first available sample.
    """

    times, values, available, _epoch = _validate_observations(observations)
    state0 = _validate_state(initial_state, "initial_state")
    scale = _validate_state(state_scale, "state_scale")
    if not np.all(scale > 0.0):
        raise ValueError("state_scale must contain strictly positive values")
    if not callable(predict_positions):
        raise ValueError("predict_positions must be callable")
    if isinstance(max_nfev, (bool, np.bool_)) or not isinstance(max_nfev, numbers.Integral):
        raise ValueError("max_nfev must be a positive integer")
    max_nfev_value = int(max_nfev)
    if max_nfev_value < 1:
        raise ValueError("max_nfev must be a positive integer")

    selected_times = np.array(times[available], dtype=np.float64, copy=True)
    selected_values = np.array(values[available].reshape(-1), dtype=np.float64, copy=True)
    rows = selected_values.size
    covariance, cholesky = _validate_covariance(measurement_covariance, rows)

    def residual(state) -> np.ndarray:
        state_array = np.array(state, dtype=np.float64, copy=True)
        if state_array.shape != (6,) or not np.isfinite(state_array).all():
            raise RuntimeError("optimizer supplied a non-finite state")
        predicted = _invoke_predictor(predict_positions, state_array, selected_times)
        raw = selected_values - predicted.reshape(-1)
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                whitened = np.linalg.solve(cholesky, raw)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
            raise RuntimeError("residual whitening failed") from exc
        if not np.isfinite(whitened).all():
            raise RuntimeError("residual whitening produced a non-finite result")
        return np.array(whitened, dtype=np.float64, copy=True)

    try:
        result = least_squares(
            residual,
            np.array(state0, dtype=np.float64, copy=True),
            jac="3-point",
            method="trf",
            loss="linear",
            x_scale=np.array(scale, dtype=np.float64, copy=True),
            ftol=1.0e-10,
            xtol=1.0e-10,
            gtol=1.0e-10,
            max_nfev=max_nfev_value,
        )
    except _CallbackOutputError:
        raise
    except _CallbackExecutionError:
        raise
    except Exception as exc:
        raise RuntimeError("SciPy least_squares failed") from exc

    if not bool(getattr(result, "success", False)):
        status = getattr(result, "status", "unknown")
        message = getattr(result, "message", "optimizer did not converge")
        raise RuntimeError(f"SciPy least_squares did not converge (status={status}): {message}")

    mean = np.array(result.x, dtype=np.float64, copy=True)
    if mean.shape != (6,) or not np.isfinite(mean).all():
        raise RuntimeError("optimizer returned a non-finite estimate")
    predicted = _invoke_predictor(predict_positions, mean, selected_times)
    residual_unwhitened = np.array(selected_values - predicted.reshape(-1), dtype=np.float64, copy=True)
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            whitened_residual = np.linalg.solve(cholesky, residual_unwhitened)
        weighted_squared_error = float(whitened_residual @ whitened_residual)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, OverflowError) as exc:
        raise RuntimeError("final residual calculation failed") from exc
    if not np.isfinite(weighted_squared_error) or weighted_squared_error < 0.0:
        raise RuntimeError("final objective is non-finite")

    # Build the *unwhitened* position Jacobian at this exact mean.  SciPy's
    # result.jac is the Jacobian of our already-whitened residual, so passing it
    # to 042 would whiten a second time.  A central difference here keeps the
    # callback contract independent of optimizer internals.
    jacobian = np.empty((rows, 6), dtype=np.float64)
    relative_step = np.cbrt(np.finfo(np.float64).eps)
    try:
        for column in range(6):
            step = relative_step * max(abs(float(mean[column])), 1.0)
            plus = np.array(mean, dtype=np.float64, copy=True)
            minus = np.array(mean, dtype=np.float64, copy=True)
            plus[column] += step
            minus[column] -= step
            plus_positions = _invoke_predictor(predict_positions, plus, selected_times)
            minus_positions = _invoke_predictor(predict_positions, minus, selected_times)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                jacobian[:, column] = ((plus_positions - minus_positions) / (2.0 * step)).reshape(-1)
    except (_CallbackOutputError, _CallbackExecutionError):
        raise
    except (FloatingPointError, ValueError, OverflowError) as exc:
        raise RuntimeError("final position Jacobian calculation failed") from exc
    if not np.isfinite(jacobian).all():
        raise RuntimeError("final position Jacobian is non-finite")
    try:
        linear = batch_linear_estimate(
            jacobian,
            np.zeros(rows, dtype=np.float64),
            covariance,
            scale,
        )
    except (ValueError, RuntimeError) as exc:
        raise RuntimeError("final local linearization is not full rank") from exc

    return {
        "mean": np.array(mean, dtype=np.float64, copy=True),
        "covariance": np.array(linear["covariance"], dtype=np.float64, copy=True),
        "residual": np.array(residual_unwhitened, dtype=np.float64, copy=True),
        "weighted_squared_error": float(weighted_squared_error),
        "rank": int(linear["rank"]),
        "singular_values": np.array(linear["singular_values"], dtype=np.float64, copy=True),
        "nfev": int(getattr(result, "nfev", 0)),
    }


__all__ = ["fit_orbit_bls"]
