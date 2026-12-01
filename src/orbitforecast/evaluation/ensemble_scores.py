"""Proper scores for finite, equally weighted empirical ensembles.

The public functions in this module intentionally accept only plain NumPy
arrays (and, for the unbatched CRPS observation, a real numeric scalar).  An
ensemble is an equally weighted empirical distribution; no sampling,
normalisation, fitting, or reduction over a batch is performed here.
"""

from __future__ import annotations

import numbers
from typing import Final

import numpy as np


_ES_BLOCK_SIZE: Final[int] = 256


def _as_float64_real_array(value: object, name: str) -> np.ndarray:
    """Validate a public array and return an independent finite float64 copy."""

    # Requiring the exact ndarray type avoids silently discarding metadata from
    # Quantity, masked-array, and other ndarray subclasses.
    if type(value) is not np.ndarray:
        raise ValueError(f"{name} must be a plain NumPy ndarray")
    if hasattr(value, "unit"):
        raise ValueError(f"{name} must be unitless; Quantity inputs are not supported")

    dtype = value.dtype
    if np.issubdtype(dtype, np.bool_):
        raise ValueError(f"{name} must not have boolean dtype")
    if not (np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating)):
        raise ValueError(f"{name} must have an integer or floating real dtype")

    try:
        # Check before conversion, then check again after conversion so finite
        # float128 values that overflow float64 are rejected explicitly.
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
        with np.errstate(over="raise", invalid="raise"):
            result = np.array(value, dtype=np.float64, copy=True)
    except FloatingPointError as error:
        raise ValueError(f"{name} cannot be represented as finite float64") from error
    except (OverflowError, ValueError, TypeError) as error:
        raise ValueError(f"{name} cannot be represented as finite float64") from error
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be representable as finite float64")
    return result


def _as_float64_real_scalar(value: object, name: str) -> float:
    """Validate the scalar observation accepted by unbatched CRPS."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (numbers.Integral, numbers.Real, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real scalar")
    if hasattr(value, "unit"):
        raise ValueError(f"{name} must be unitless; Quantity inputs are not supported")
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = np.float64(value)
    except (FloatingPointError, OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real scalar") from error
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(result)


def _validate_crps_inputs(
    samples: object, observed: object
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(samples64, observed64, batched)`` for the CRPS API."""

    values = _as_float64_real_array(samples, "samples")
    if values.ndim not in (1, 2):
        raise ValueError("samples must have shape (S,) or (B, S)")
    if values.shape[-1] <= 0 or (values.ndim == 2 and values.shape[0] <= 0):
        raise ValueError("samples must have nonempty S (and B when batched)")

    if values.ndim == 1:
        return values, np.asarray(_as_float64_real_scalar(observed, "observed"), dtype=np.float64), False

    target = _as_float64_real_array(observed, "observed")
    if target.ndim != 1 or target.shape != (values.shape[0],):
        raise ValueError("batched samples require observed with exact shape (B,)")
    return values, target, True


def _validate_es_inputs(
    samples: object, observed: object
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(samples64, observed64, batched)`` for the ES API."""

    values = _as_float64_real_array(samples, "samples")
    if values.ndim not in (2, 3):
        raise ValueError("samples must have shape (S, d) or (B, S, d)")
    if values.shape[-2] <= 0 or values.shape[-1] <= 0:
        raise ValueError("samples must have nonempty S and d")
    if values.ndim == 3 and values.shape[0] <= 0:
        raise ValueError("samples must have nonempty B")

    if values.ndim == 2:
        target = _as_float64_real_array(observed, "observed")
        if target.ndim != 1 or target.shape != (values.shape[-1],):
            raise ValueError("unbatched samples require observed with exact shape (d,)")
        return values, target, False

    target = _as_float64_real_array(observed, "observed")
    expected = (values.shape[0], values.shape[-1])
    if target.ndim != 2 or target.shape != expected:
        raise ValueError("batched samples require observed with exact shape (B, d)")
    return values, target, True


def _crps_rows(values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Compute one CRPS per row from validated float64 arrays.

    Sorting gives the V-statistic pairwise term in O(S log S) time and O(S)
    extra memory.  Long-double accumulation reduces cancellation on platforms
    that provide extended precision; the public result remains float64.
    """

    rows = values if values.ndim == 2 else values[np.newaxis, :]
    y = targets if targets.ndim == 1 else targets.reshape(-1)
    sample_count = rows.shape[1]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            sorted_rows = np.sort(rows, axis=1)
            # Cast before subtraction: a valid finite float64 input pair can
            # have a finite real difference that overflows float64 only when
            # the requested score itself cannot be represented as float64.
            extended_rows = sorted_rows.astype(np.longdouble)
            extended_y = y.astype(np.longdouble)
            abs_to_observed = np.abs(extended_rows - extended_y[:, None])
            first = np.sum(abs_to_observed, axis=1, dtype=np.longdouble) / sample_count
            coefficients = np.arange(sample_count, dtype=np.longdouble) * 2.0 - sample_count + 1.0
            # The coefficients sum to zero.  Centering each row at its first
            # order statistic avoids multiplying a large common offset by S
            # and materially improves translation invariance.
            centered_rows = extended_rows - extended_rows[:, :1]
            pair_sum = np.sum(centered_rows * coefficients[None, :], axis=1, dtype=np.longdouble)
            # For sorted samples, ``sum_i c_i*x_i`` is half of the ordered
            # pairwise absolute-distance sum.  The outer 1/2 in the CRPS
            # definition therefore leaves ``T / S**2`` here.
            second = pair_sum / (sample_count * sample_count)
            scores = first - second
    except (FloatingPointError, OverflowError, ValueError) as error:
        raise ValueError("CRPS produced a non-finite intermediate") from error

    result = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("CRPS produced a non-finite result")
    # Roundoff can make an exactly zero score very slightly negative after the
    # subtraction of the two nonnegative V-statistic terms.
    result = np.maximum(result, 0.0)
    return result


def empirical_crps(samples: object, observed: object) -> float | np.ndarray:
    """Return the empirical CRPS of an equally weighted finite ensemble.

    ``samples`` has shape ``(S,)`` or ``(B, S)``.  For unbatched input,
    ``observed`` is a finite real scalar; for batched input it is a finite
    real ndarray with exact shape ``(B,)``.  The returned value is a Python
    ``float`` or a float64 ``(B,)`` array, with no batch averaging.

    The statistic is the V-statistic

    ``mean(abs(x_i-y)) - mean(abs(x_i-x_j)) / 2``

    and therefore includes the zero diagonal terms and uses ``S**2`` in the
    pairwise mean.  CRPS has the same units as the supplied scalar quantity.
    """

    values, target, batched = _validate_crps_inputs(samples, observed)
    result = _crps_rows(values, target)
    if not batched:
        return float(result[0])
    return result


def _euclidean_sum_to_observed(rows: np.ndarray, target: np.ndarray) -> np.longdouble:
    """Compute the sum of distances from rows to one observation in blocks."""

    total = np.longdouble(0.0)
    for start in range(0, rows.shape[0], _ES_BLOCK_SIZE):
        block = rows[start : start + _ES_BLOCK_SIZE]
        try:
            with np.errstate(over="raise", invalid="raise"):
                differences = block - target
                squared = differences * differences
                norms = np.sqrt(np.sum(squared, axis=1, dtype=np.float64))
        except (FloatingPointError, OverflowError, ValueError) as error:
            raise ValueError("Energy score produced a non-finite intermediate") from error
        if not np.isfinite(norms).all():
            raise ValueError("Energy score produced a non-finite intermediate")
        total += np.sum(norms, dtype=np.longdouble)
    return total


def _euclidean_pair_sum(rows: np.ndarray) -> np.longdouble:
    """Compute ``sum_ij ||x_i-x_j||`` with fixed-size pairwise blocks."""

    total = np.longdouble(0.0)
    count = rows.shape[0]
    for row_start in range(0, count, _ES_BLOCK_SIZE):
        left = rows[row_start : row_start + _ES_BLOCK_SIZE]
        for col_start in range(0, count, _ES_BLOCK_SIZE):
            right = rows[col_start : col_start + _ES_BLOCK_SIZE]
            try:
                with np.errstate(over="raise", invalid="raise"):
                    # The block is at most 256x256xd; no SxSxd tensor is ever
                    # allocated, and in particular no batch-wide pair tensor.
                    differences = left[:, None, :] - right[None, :, :]
                    squared = differences * differences
                    norms = np.sqrt(np.sum(squared, axis=2, dtype=np.float64))
            except (FloatingPointError, OverflowError, ValueError) as error:
                raise ValueError("Energy score produced a non-finite intermediate") from error
            if not np.isfinite(norms).all():
                raise ValueError("Energy score produced a non-finite intermediate")
            total += np.sum(norms, dtype=np.longdouble)
    return total


def _energy_rows(values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Compute one energy score per validated ``(S,d)`` row."""

    rows = values if values.ndim == 3 else values[np.newaxis, :, :]
    observations = targets if targets.ndim == 2 else targets[np.newaxis, :]
    sample_count = rows.shape[1]
    scores: list[float] = []
    for ensemble, target in zip(rows, observations):
        if ensemble.shape[1] == 1:
            # In one dimension the Euclidean norm is the absolute value, so
            # share the CRPS implementation and guarantee d=1 equivalence.
            one_dim = _crps_rows(ensemble[:, 0], target[:1])[0]
            scores.append(float(one_dim))
            continue
        first = _euclidean_sum_to_observed(ensemble, target) / sample_count
        second = _euclidean_pair_sum(ensemble) / (2.0 * sample_count * sample_count)
        score = first - second
        try:
            score64 = float(score)
        except (OverflowError, ValueError) as error:
            raise ValueError("Energy score produced a non-finite result") from error
        if not np.isfinite(score64):
            raise ValueError("Energy score produced a non-finite result")
        scores.append(max(score64, 0.0))
    return np.asarray(scores, dtype=np.float64)


def empirical_energy_score(samples: object, observed: object) -> float | np.ndarray:
    """Return the empirical energy score of an equally weighted ensemble.

    ``samples`` has shape ``(S, d)`` or ``(B, S, d)`` and ``observed`` has
    exact shape ``(d,)`` or ``(B, d)`` respectively.  The result is a scalar
    Python ``float`` or float64 ``(B,)`` array; batches are never averaged.
    The score is ``mean(||x_i-y||) - mean(||x_i-x_j||)/2`` with the diagonal
    included.  Inputs must already share a meaningful scale; no automatic
    standardisation is performed.
    """

    values, target, batched = _validate_es_inputs(samples, observed)
    result = _energy_rows(values, target)
    if not batched:
        return float(result[0])
    return result


__all__ = ["empirical_crps", "empirical_energy_score"]
