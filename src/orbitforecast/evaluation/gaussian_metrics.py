"""Validated Gaussian error and interval metrics.

The functions in this module deliberately operate on plain NumPy ndarrays.
They are evaluation primitives rather than probabilistic-model constructors:
the caller supplies errors, covariance matrices, or interval bounds that are
already expressed in one consistent coordinate system and unit.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np


_SYMMETRY_RTOL: Final[float] = 1.0e-12
_SYMMETRY_ATOL: Final[float] = 1.0e-14
_TWO_PI_LOG: Final[float] = math.log(2.0 * math.pi)


def _as_float64_real_array(value: object, name: str) -> np.ndarray:
    """Validate a public array before converting it to float64.

    Public inputs are intentionally restricted to ordinary NumPy arrays with
    an integer or floating dtype.  In particular, checking the dtype before a
    cast prevents booleans, strings, complex values, object arrays, and unit
    quantities from being silently interpreted as numbers.
    """

    # Quantity is an ndarray subclass in common unit libraries.  Requiring the
    # exact ndarray type also excludes masked arrays and other subclasses whose
    # metadata would be discarded by a numeric cast.
    if type(value) is not np.ndarray:
        raise ValueError(f"{name} must be a plain NumPy ndarray")
    if hasattr(value, "unit"):
        raise ValueError(f"{name} must be unitless; Quantity inputs are not supported")

    dtype = value.dtype
    if np.issubdtype(dtype, np.bool_):
        raise ValueError(f"{name} must not have boolean dtype")
    if not (np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating)):
        raise ValueError(f"{name} must have an integer or floating real dtype")

    # Check the original representation before conversion, then make an
    # independent float64 array.  The second check catches finite extended
    # precision values that overflow the required internal representation.
    try:
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
        with np.errstate(over="raise", invalid="raise"):
            result = np.array(value, dtype=np.float64, copy=True)
    except FloatingPointError as error:
        raise ValueError(f"{name} cannot be represented as finite float64") from error
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be representable as finite float64")
    return result


def _validate_error(err: object) -> tuple[np.ndarray, int, int | None]:
    """Return ``(err64, dimension, batch_size)`` after shape validation."""

    errors = _as_float64_real_array(err, "err")
    if errors.ndim == 1:
        dimension = errors.shape[0]
        if dimension <= 0:
            raise ValueError("err must have a nonempty shape (d,)")
        return errors, dimension, None
    if errors.ndim == 2:
        batch, dimension = errors.shape
        if batch <= 0 or dimension <= 0:
            raise ValueError("err must have a nonempty shape (B, d)")
        return errors, dimension, batch
    raise ValueError("err must have shape (d,) or (B, d); implicit broadcasting is forbidden")


def _symmetric_within_tolerance(matrix: np.ndarray) -> bool:
    """Check symmetry without allowing non-finite intermediate arithmetic."""

    try:
        with np.errstate(over="raise", invalid="raise"):
            difference = np.abs(matrix - np.swapaxes(matrix, -1, -2))
            scale = _SYMMETRY_ATOL + _SYMMETRY_RTOL * np.abs(
                np.swapaxes(matrix, -1, -2)
            )
            return bool(np.less_equal(difference, scale).all())
    except FloatingPointError:
        return False


def _validated_covariances(
    cov: object, *, dimension: int, batch_size: int | None
) -> np.ndarray:
    """Validate covariance shape, symmetry, and strict positive definiteness."""

    covariances = _as_float64_real_array(cov, "cov")
    expected = (dimension, dimension) if batch_size is None else (batch_size, dimension, dimension)
    if covariances.shape != expected:
        raise ValueError(
            f"cov must have exact shape {expected}; cross-batch broadcasting is forbidden"
        )
    if not _symmetric_within_tolerance(covariances):
        raise ValueError(
            f"cov must be symmetric within rtol={_SYMMETRY_RTOL:g}, "
            f"atol={_SYMMETRY_ATOL:g}"
        )

    # Treat values within the documented symmetry tolerance as the same
    # covariance.  Dividing before adding avoids overflow for a valid matrix
    # whose entries are close to the largest float64 values.
    try:
        with np.errstate(over="raise", invalid="raise"):
            symmetric = 0.5 * covariances + 0.5 * np.swapaxes(covariances, -1, -2)
    except FloatingPointError as error:
        raise ValueError("covariance symmetrization produced a non-finite value") from error
    if not np.isfinite(symmetric).all():
        raise ValueError("covariance symmetrization produced a non-finite value")
    return symmetric


def _factorized_covariances(
    err: object, cov: object
) -> tuple[np.ndarray, list[np.ndarray], int, int | None]:
    """Validate inputs and return errors plus one Cholesky factor per sample."""

    errors, dimension, batch_size = _validate_error(err)
    covariances = _validated_covariances(cov, dimension=dimension, batch_size=batch_size)
    matrices = [covariances] if batch_size is None else list(covariances)
    factors: list[np.ndarray] = []
    for index, matrix in enumerate(matrices):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                factor = np.linalg.cholesky(matrix)
        except (FloatingPointError, np.linalg.LinAlgError, TypeError) as error:
            label = "cov" if batch_size is None else f"cov[{index}]"
            raise ValueError(f"{label} must be strictly positive definite") from error
        if not np.isfinite(factor).all() or np.any(np.diag(factor) <= 0.0):
            label = "cov" if batch_size is None else f"cov[{index}]"
            raise ValueError(f"{label} Cholesky factor is non-finite or not positive")
        factors.append(factor)
    return errors, factors, dimension, batch_size


def _metric_terms(
    err: object, cov: object, *, include_logdet: bool
) -> tuple[float | np.ndarray, float | np.ndarray | None, int]:
    """Compute quadratic forms and optionally log determinants."""

    errors, factors, dimension, batch_size = _factorized_covariances(err, cov)
    samples = [errors] if batch_size is None else list(errors)
    quadratic: list[float] = []
    logdets: list[float] | None = [] if include_logdet else None
    for index, (sample, factor) in enumerate(zip(samples, factors)):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                # Solve L y = err, then err.T cov^-1 err = y.T y.
                whitened = np.linalg.solve(factor, sample)
                value = np.sum(whitened * whitened, dtype=np.float64)
                logdet = (
                    2.0 * np.sum(np.log(np.diag(factor)), dtype=np.float64)
                    if include_logdet
                    else None
                )
        except (FloatingPointError, np.linalg.LinAlgError, TypeError) as error:
            label = "err/cov" if batch_size is None else f"err/cov[{index}]"
            raise ValueError(f"{label} produced a non-finite Gaussian metric") from error
        if (
            not np.isfinite(whitened).all()
            or not np.isfinite(value)
            or (include_logdet and (logdet is None or not np.isfinite(logdet)))
        ):
            label = "err/cov" if batch_size is None else f"err/cov[{index}]"
            raise ValueError(f"{label} produced a non-finite Gaussian metric")
        quadratic.append(float(value))
        if include_logdet:
            assert logdets is not None and logdet is not None
            logdets.append(float(logdet))

    if batch_size is None:
        return quadratic[0], (logdets[0] if logdets is not None else None), dimension
    return (
        np.asarray(quadratic, dtype=np.float64),
        (np.asarray(logdets, dtype=np.float64) if logdets is not None else None),
        dimension,
    )


def normalized_squared_error(err: object, cov: object) -> float | np.ndarray:
    """Return ``err.T @ cov^-1 @ err`` per sample.

    ``err`` has shape ``(d,)`` or ``(B, d)``.  ``cov`` must have exactly the
    corresponding shape ``(d, d)`` or ``(B, d, d)``; a batch covariance is not
    broadcast to multiple errors.  A scalar float is returned for one sample,
    and a float64 ``(B,)`` array for a batch.
    """

    quadratic, _, _ = _metric_terms(err, cov, include_logdet=False)
    return quadratic


def gaussian_nll(err: object, cov: object) -> float | np.ndarray:
    """Return the per-sample multivariate Gaussian negative log likelihood.

    The result is ``0.5 * (d*log(2*pi) + logdet(cov) + quadratic)``.  No
    averaging or reduction over a batch is performed.
    """

    quadratic, logdet, dimension = _metric_terms(err, cov, include_logdet=True)
    assert logdet is not None
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = 0.5 * (dimension * _TWO_PI_LOG + logdet + quadratic)
    except FloatingPointError as error:
        raise ValueError("gaussian_nll produced a non-finite result") from error
    if not np.isfinite(result).all():
        raise ValueError("gaussian_nll produced a non-finite result")
    if np.ndim(result) == 0:
        return float(result)
    return np.asarray(result, dtype=np.float64)


def interval_coverage(
    observed: object, lower: object, upper: object
) -> tuple[np.ndarray, np.ndarray]:
    """Return marginal per-dimension coverage and mean interval width.

    All three inputs must be plain finite real ndarrays with the same nonempty
    shape ``(B, d)``.  Bounds are inclusive.  The returned tuple is
    ``(coverage, mean_width)``, each a float64 array with shape ``(d,)``.
    These are statistics of the supplied intervals only; no confidence
    interval is inferred by this function.
    """

    values = _as_float64_real_array(observed, "observed")
    lows = _as_float64_real_array(lower, "lower")
    highs = _as_float64_real_array(upper, "upper")
    if values.ndim != 2 or values.shape[0] <= 0 or values.shape[1] <= 0:
        raise ValueError("observed must have a nonempty shape (B, d)")
    if lows.shape != values.shape or highs.shape != values.shape:
        raise ValueError("observed, lower, and upper must have exactly the same shape (B, d)")
    try:
        with np.errstate(invalid="raise"):
            invalid_bounds = np.greater(lows, highs)
    except FloatingPointError as error:
        raise ValueError("lower and upper bounds are not comparable finite values") from error
    if invalid_bounds.any():
        raise ValueError("lower must not exceed upper")

    try:
        with np.errstate(over="raise", invalid="raise"):
            inside = (values >= lows) & (values <= highs)
            coverage = np.mean(inside, axis=0, dtype=np.float64)
            mean_width = np.mean(highs - lows, axis=0, dtype=np.float64)
    except FloatingPointError as error:
        raise ValueError("interval metric produced a non-finite intermediate") from error
    if not np.isfinite(coverage).all() or not np.isfinite(mean_width).all():
        raise ValueError("interval metric produced a non-finite result")
    return np.asarray(coverage, dtype=np.float64), np.asarray(mean_width, dtype=np.float64)


__all__ = ["gaussian_nll", "interval_coverage", "normalized_squared_error"]
