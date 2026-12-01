"""Per-time Gaussian ensemble calibration summaries.

The public entry point in this module evaluates independently supplied
trajectory errors against one covariance per trajectory and time.  It keeps
the time axis intact: a sample at one time is never pooled with a sample at a
different time when calculating either a score or an acceptance interval.
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np
from scipy.stats import binom, chi2

from orbitforecast.evaluation.gaussian_metrics import (
    gaussian_nll,
    normalized_squared_error,
)


def _validate_numeric_array(value: Any, name: str, ndim: int) -> np.ndarray:
    """Validate shape/dtype and return an independent float64 copy.

    Unlike :func:`gaussian_metrics.normalized_squared_error`, this internal
    conversion deliberately permits non-finite values.  Missing trajectory
    entries are allowed to contain NaNs and are skipped before any numerical
    validation; finite/SPD validation of effective entries is delegated to
    the published Gaussian metric primitives.
    """

    if type(value) is not np.ndarray:
        raise ValueError(f"{name} must be a plain NumPy ndarray")
    if hasattr(value, "unit"):
        raise ValueError(f"{name} must be unitless; Quantity inputs are not supported")
    dtype = value.dtype
    if np.issubdtype(dtype, np.bool_):
        raise ValueError(f"{name} must not have boolean dtype")
    if not (np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating)):
        raise ValueError(f"{name} must have an integer or floating real dtype")
    if value.ndim != ndim or any(size <= 0 for size in value.shape):
        raise ValueError(f"{name} must have a nonempty shape with {ndim} dimensions")
    try:
        # Conversion is only a representation step here.  Do not reject
        # infinities before applying ``valid``: the contract permits missing
        # rows to be arbitrary non-finite sentinels, and effective rows are
        # checked by the Gaussian primitives below.
        result = np.array(value, dtype=np.float64, copy=True)
    except (FloatingPointError, OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} cannot be represented as float64") from error
    return result


def _validate_probability(value: Any, name: str) -> float:
    """Validate a finite, non-bool real scalar in the open unit interval."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (numbers.Real, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite non-bool real scalar in (0, 1)")
    if isinstance(value, np.ndarray):
        raise ValueError(f"{name} must be a scalar, not an ndarray")
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = float(value)
    except (FloatingPointError, OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite non-bool real scalar in (0, 1)") from error
    if not np.isfinite(result) or not 0.0 < result < 1.0:
        raise ValueError(f"{name} must be a finite non-bool real scalar in (0, 1)")
    return result


def _validate_valid_mask(value: Any, expected_shape: tuple[int, int]) -> np.ndarray:
    """Validate and copy the trajectory/time validity mask."""

    if type(value) is not np.ndarray or value.dtype != np.dtype(bool):
        raise ValueError("valid must be a plain boolean NumPy ndarray")
    if value.shape != expected_shape:
        raise ValueError(f"valid must have exact shape {expected_shape}")
    return np.array(value, dtype=bool, copy=True)


def summarize_gaussian_ensemble(
    errors: Any,
    covariances: Any,
    valid: Any,
    *,
    probability: Any = 0.95,
    alpha: Any = 0.01,
) -> dict[str, np.ndarray]:
    """Summarize Gaussian scores independently at each time index.

    Parameters
    ----------
    errors:
        Plain real array with shape ``(N, T, d)``.  Each effective row is an
        error vector in the same coordinates and units as its covariance.
    covariances:
        Plain real array with shape ``(N, T, d, d)``.  Effective matrices are
        checked for the same symmetry tolerance and strict positive
        definiteness as the published Gaussian metrics.
    valid:
        Plain boolean array with shape ``(N, T)``.  False rows are skipped
        entirely; their values may be NaN sentinels.
    probability, alpha:
        Finite non-bool real scalars in ``(0, 1)``.  ``probability`` sets the
        ellipsoid threshold and ``alpha`` sets both two-sided mean and
        coverage-count intervals.

    Returns
    -------
    dict[str, numpy.ndarray]
        Independent float64 arrays for per-sample squared error/NLL,
        per-time counts and means, ellipsoid coverage, and the two-sided
        acceptance bounds.  Invalid sample entries are NaN.  A time with no
        valid samples has NaN in every field except its integer count of zero.
    """

    probability_value = _validate_probability(probability, "probability")
    alpha_value = _validate_probability(alpha, "alpha")

    error_values = _validate_numeric_array(errors, "errors", 3)
    covariance_values = _validate_numeric_array(covariances, "covariances", 4)
    n_samples, time_count, dimension = error_values.shape
    expected_covariance_shape = (n_samples, time_count, dimension, dimension)
    if covariance_values.shape != expected_covariance_shape:
        raise ValueError(
            f"covariances must have exact shape {expected_covariance_shape}; "
            "implicit broadcasting is forbidden"
        )
    valid_values = _validate_valid_mask(valid, (n_samples, time_count))

    squared_error = np.full((n_samples, time_count), np.nan, dtype=np.float64)
    nll = np.full((n_samples, time_count), np.nan, dtype=np.float64)
    count = np.zeros(time_count, dtype=np.int64)
    mean_squared_error = np.full(time_count, np.nan, dtype=np.float64)
    mean_nll = np.full(time_count, np.nan, dtype=np.float64)
    coverage = np.full(time_count, np.nan, dtype=np.float64)
    mean_bounds = np.full((time_count, 2), np.nan, dtype=np.float64)
    coverage_count_bounds = np.full((time_count, 2), np.nan, dtype=np.float64)

    # Calling the published metric primitives on each time slice both reuses
    # their SPD/symmetry implementation and makes the independent-sample
    # boundary explicit.  In particular, no hidden N*T flattening can change
    # the interval degrees of freedom.
    for time_index in range(time_count):
        selected = valid_values[:, time_index]
        sample_count = int(np.count_nonzero(selected))
        count[time_index] = sample_count
        if sample_count == 0:
            continue

        selected_errors = np.array(error_values[selected, time_index, :], copy=True)
        selected_covariances = np.array(
            covariance_values[selected, time_index, :, :], copy=True
        )
        # These calls validate finite effective errors, covariance symmetry,
        # and strict SPD.  A row masked invalid is never passed to them.
        selected_squared = np.asarray(
            normalized_squared_error(selected_errors, selected_covariances),
            dtype=np.float64,
        )
        selected_nll = np.asarray(
            gaussian_nll(selected_errors, selected_covariances), dtype=np.float64
        )
        if selected_squared.shape != (sample_count,) or selected_nll.shape != (sample_count,):
            raise ValueError("Gaussian metric primitives returned an unexpected shape")
        squared_error[selected, time_index] = selected_squared
        nll[selected, time_index] = selected_nll

        mean_squared_error[time_index] = float(np.mean(selected_squared, dtype=np.float64))
        mean_nll[time_index] = float(np.mean(selected_nll, dtype=np.float64))
        threshold = float(chi2.ppf(probability_value, dimension))
        coverage[time_index] = float(
            np.mean(selected_squared <= threshold, dtype=np.float64)
        )

        mean_quantiles = np.asarray(
            chi2.ppf([alpha_value / 2.0, 1.0 - alpha_value / 2.0], sample_count * dimension),
            dtype=np.float64,
        )
        mean_bounds[time_index] = mean_quantiles / float(sample_count)
        count_quantiles = np.asarray(
            binom.ppf(
                [alpha_value / 2.0, 1.0 - alpha_value / 2.0],
                sample_count,
                probability_value,
            ),
            dtype=np.float64,
        )
        coverage_count_bounds[time_index] = count_quantiles

    return {
        "squared_error": np.array(squared_error, dtype=np.float64, copy=True),
        "nll": np.array(nll, dtype=np.float64, copy=True),
        "count": np.array(count, dtype=np.int64, copy=True),
        "mean_squared_error": np.array(mean_squared_error, dtype=np.float64, copy=True),
        "mean_nll": np.array(mean_nll, dtype=np.float64, copy=True),
        "coverage": np.array(coverage, dtype=np.float64, copy=True),
        "mean_bounds": np.array(mean_bounds, dtype=np.float64, copy=True),
        "coverage_count_bounds": np.array(
            coverage_count_bounds, dtype=np.float64, copy=True
        ),
    }


__all__ = ["summarize_gaussian_ensemble"]
