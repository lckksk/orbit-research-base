"""Batch linear weighted least-squares estimation.

The public function in this module solves a finite, deterministic linear
observation problem with a known SPD measurement covariance.  Inputs are
unitless NumPy arrays: callers own the coordinate, time, and physical-unit
conventions.  Whitening is performed with a Cholesky factor and the whitened
design is solved with NumPy's SVD using stable linear solves.
"""

from __future__ import annotations

import numpy as np


def _float64_copy(value, name: str) -> np.ndarray:
    """Validate an ordinary numeric ndarray and make a private float64 copy."""

    if type(value) is not np.ndarray:
        raise ValueError(f"{name} must be an ordinary numpy.ndarray")
    # ``b`` is deliberately not included: boolean arrays are not numeric
    # measurements/designs for this API, even though NumPy can cast them.
    if value.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have an integer or floating dtype")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            copied = np.array(value, dtype=np.float64, copy=True)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} cannot be represented as finite float64") from exc
    if not np.isfinite(copied).all():
        raise ValueError(f"{name} must contain only finite values")
    return copied


def _finite_or_value_error(value: np.ndarray, name: str) -> None:
    if not np.isfinite(value).all():
        raise ValueError(f"{name} computation produced a non-finite result")


def batch_linear_estimate(
    design,
    observations,
    measurement_covariance,
    state_scale,
):
    """Estimate a linear state with known correlated measurement covariance.

    Parameters
    ----------
    design : ndarray, shape (M, n)
        Design matrix in the original measurement/state units.
    observations : ndarray, shape (M,)
        Measurement vector in the original measurement units.
    measurement_covariance : ndarray, shape (M, M)
        Finite, strictly symmetric-positive-definite covariance ``R``.
        Symmetry is accepted only within the contract's relative tolerance;
        the accepted matrix is then safely symmetrized before Cholesky.
    state_scale : ndarray, shape (n,)
        Strictly positive physical scale for each state component.  The
        returned ``mean`` is in the original physical state units.

    Returns
    -------
    dict
        Exactly ``mean``, ``covariance``, ``residual``,
        ``weighted_squared_error``, ``rank``, and ``singular_values``.

    Notes
    -----
    The implementation whitens ``A @ diag(scale)`` and ``b`` by the
    Cholesky factor of ``R``.  SVD rank is counted using the fixed threshold
    ``1e-12 * largest_singular_value``.  Covariance is propagated from the
    known absolute ``R`` and is not scaled by residual variance or degrees of
    freedom.
    """

    design_array = _float64_copy(design, "design")
    observations_array = _float64_copy(observations, "observations")
    covariance_array = _float64_copy(measurement_covariance, "measurement_covariance")
    scale_array = _float64_copy(state_scale, "state_scale")

    if design_array.ndim != 2:
        raise ValueError("design must have shape (M, n)")
    m, n = design_array.shape
    if n < 1 or m < n:
        raise ValueError("design must satisfy M >= n >= 1")
    if observations_array.shape != (m,):
        raise ValueError("observations must have shape (M,)")
    if covariance_array.shape != (m, m):
        raise ValueError("measurement_covariance must have shape (M, M)")
    if scale_array.shape != (n,):
        raise ValueError("state_scale must have shape (n,)")
    if not np.all(scale_array > 0.0):
        raise ValueError("state_scale must contain strictly positive values")

    # R is accepted as symmetric only under the fixed relative tolerance.
    # Symmetrization happens only after this check; it cannot repair a visibly
    # asymmetric matrix or turn a non-SPD symmetric matrix into an accepted one.
    with np.errstate(over="ignore", invalid="ignore"):
        covariance_max = float(np.max(np.abs(covariance_array)))
        symmetry_error = float(np.max(np.abs(covariance_array - covariance_array.T)))
    if not np.isfinite(covariance_max) or not np.isfinite(symmetry_error):
        raise ValueError("measurement_covariance symmetry check is non-finite")
    if symmetry_error > 1e-12 * covariance_max:
        raise ValueError("measurement_covariance must be symmetric within tolerance")
    covariance_symmetric = (covariance_array + covariance_array.T) * 0.5
    _finite_or_value_error(covariance_symmetric, "measurement_covariance symmetrization")

    try:
        # R = L L.T.  Cholesky rejects zero/negative eigenvalues; no jitter,
        # projection, clipping, or eigenvalue alteration is performed.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            cholesky = np.linalg.cholesky(covariance_symmetric)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
        raise ValueError("measurement_covariance must be strictly SPD") from exc
    _finite_or_value_error(cholesky, "measurement_covariance factorization")

    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            scaled_design = design_array * scale_array
            whitened_design = np.linalg.solve(cholesky, scaled_design)
            whitened_observations = np.linalg.solve(cholesky, observations_array)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
        raise ValueError("whitening failed") from exc
    _finite_or_value_error(scaled_design, "scaled design")
    _finite_or_value_error(whitened_design, "whitened design")
    _finite_or_value_error(whitened_observations, "whitened observations")

    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            left_vectors, singular_values, right_vectors_transposed = np.linalg.svd(
                whitened_design, full_matrices=False
            )
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
        raise ValueError("SVD of whitened design failed") from exc
    singular_values = np.array(singular_values, dtype=np.float64, copy=True)
    _finite_or_value_error(singular_values, "singular values")
    if singular_values.shape != (n,) or singular_values.size == 0:
        raise ValueError("SVD returned an invalid singular-value shape")
    largest = float(singular_values[0])
    if not np.isfinite(largest) or largest <= 0.0:
        raise ValueError("whitened design has no positive singular value")
    rank = int(np.count_nonzero(singular_values > 1e-12 * largest))
    if rank < n:
        raise ValueError("whitened design is rank deficient")

    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            # z is the scaled-state estimate; mean is returned in physical
            # units after reversing the caller-provided state scale.
            scaled_mean = right_vectors_transposed.T @ (
                (left_vectors.T @ whitened_observations) / singular_values
            )
            mean = scale_array * scaled_mean
            # Form D V diag(1/s) first and multiply it by its transpose.  This
            # is algebraically the specified D V diag(1/s**2) V.T D, while
            # avoiding an intermediate ``s**2`` overflow for large but valid
            # physical scales (for example scale=1e155 and s=1e155).
            scaled_covariance_factor = (
                scale_array[:, None] * right_vectors_transposed.T
            ) / singular_values[None, :]
            covariance = scaled_covariance_factor @ scaled_covariance_factor.T
            residual = observations_array - design_array @ mean
            whitened_residual = np.linalg.solve(cholesky, residual)
            weighted_squared_error = float(whitened_residual @ whitened_residual)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, OverflowError) as exc:
        raise ValueError("least-squares computation failed") from exc

    mean = np.array(mean, dtype=np.float64, copy=True)
    covariance = np.array(covariance, dtype=np.float64, copy=True)
    residual = np.array(residual, dtype=np.float64, copy=True)
    _finite_or_value_error(mean, "mean")
    _finite_or_value_error(covariance, "covariance")
    _finite_or_value_error(residual, "residual")
    if not np.isfinite(weighted_squared_error) or weighted_squared_error < 0.0:
        raise ValueError("weighted squared error must be finite and non-negative")
    # Roundoff can make an otherwise symmetric covariance differ at the last
    # bit.  This is a representational cleanup, not an SPD repair.
    covariance = (covariance + covariance.T) * 0.5
    _finite_or_value_error(covariance, "covariance symmetrization")

    return {
        "mean": mean,
        "covariance": covariance,
        "residual": residual,
        "weighted_squared_error": float(weighted_squared_error),
        "rank": int(rank),
        "singular_values": singular_values,
    }
