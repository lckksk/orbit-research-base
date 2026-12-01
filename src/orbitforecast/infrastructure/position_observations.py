"""Deterministic Cartesian position-observation construction.

This module deliberately operates on already-processed Cartesian positions.  It
does not model a receiver, GNSS signal propagation, or a noise distribution.
"""

from __future__ import annotations

import numbers

import numpy as np


def _as_float64_array(value, name: str) -> np.ndarray:
    """Validate an ordinary numeric ndarray and return an independent float64 copy."""

    # The contract intentionally excludes ndarray subclasses (including
    # Quantity-like array wrappers) before any coercion can hide their type.
    if type(value) is not np.ndarray:
        raise ValueError(f"{name} must be an ordinary numpy.ndarray")
    if value.dtype.kind not in "iu f".replace(" ", ""):
        raise ValueError(f"{name} must have an integer or floating dtype")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            converted = np.array(value, dtype=np.float64, copy=True)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} cannot be represented as float64") from exc
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} must contain only finite values")
    return converted


def _validate_epoch(epoch_tai_jd) -> tuple[float, float]:
    if not isinstance(epoch_tai_jd, tuple) or len(epoch_tai_jd) != 2:
        raise ValueError("epoch_tai_jd must be a length-2 tuple")

    converted: list[float] = []
    for item in epoch_tai_jd:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Real):
            raise ValueError("epoch_tai_jd entries must be real scalar numbers")
        try:
            value = float(item)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("epoch_tai_jd entries must be representable as float64") from exc
        if not np.isfinite(value):
            raise ValueError("epoch_tai_jd entries must be finite")
        converted.append(value)
    return (converted[0], converted[1])


def build_position_observations(
    times,
    truth_states,
    noise_samples,
    systematic_bias,
    available,
    *,
    epoch_tai_jd,
    frame="GCRS",
):
    """Build a deterministic Cartesian position-observation package.

    Parameters are ordinary NumPy arrays with a shared sample count ``N``.
    ``truth_states`` stores ``[x, y, z, vx, vy, vz]`` in SI units, while the
    two perturbation arrays store position offsets in metres.  ``available``
    controls only which computed positions are exposed in ``observations``;
    all arithmetic is still performed and checked for finite results.

    ``epoch_tai_jd`` is a two-part TAI Julian Date tuple.  Its values are
    validated but not converted or otherwise interpreted.
    """

    if not isinstance(frame, str) or frame != "GCRS":
        raise ValueError("frame must be the string 'GCRS'")
    epoch = _validate_epoch(epoch_tai_jd)

    times_array = _as_float64_array(times, "times")
    truth_array = _as_float64_array(truth_states, "truth_states")
    noise_array = _as_float64_array(noise_samples, "noise_samples")
    bias_array = _as_float64_array(systematic_bias, "systematic_bias")

    if type(available) is not np.ndarray or available.dtype.kind != "b":
        raise ValueError("available must be an ordinary bool numpy.ndarray")
    available_array = np.array(available, dtype=bool, copy=True)

    if times_array.ndim != 1 or times_array.shape[0] == 0:
        raise ValueError("times must have non-empty shape (N,)")
    n = times_array.shape[0]
    if truth_array.shape != (n, 6):
        raise ValueError("truth_states must have shape (N, 6)")
    if noise_array.shape != (n, 3):
        raise ValueError("noise_samples must have shape (N, 3)")
    if bias_array.shape != (n, 3):
        raise ValueError("systematic_bias must have shape (N, 3)")
    if available_array.shape != (n,):
        raise ValueError("available must have shape (N,)")
    if np.any(times_array < 0.0) or (n > 1 and not np.all(np.diff(times_array) > 0.0)):
        raise ValueError("times must be non-negative and strictly increasing")

    # The addition is deliberately evaluated before applying the availability
    # mask.  An overflow in an unavailable row is still invalid input/result.
    with np.errstate(over="ignore", invalid="ignore"):
        expected = truth_array[:, :3] + noise_array + bias_array
    if not np.isfinite(expected).all():
        raise ValueError("position arithmetic produced a non-finite result")

    values = expected.copy()
    values[~available_array, :] = np.nan

    observations = {
        "times": times_array.copy(),
        "values": values,
        "available": available_array.copy(),
        "epoch_tai_jd": epoch,
        "frame": frame,
        "center": "Earth",
        "position_unit": "m",
        "time_unit": "s (TAI offset)",
    }
    diagnostics = {
        "truth_states": truth_array.copy(),
        "ideal_measurement": truth_array[:, :3].copy(),
        "noise_sample": noise_array.copy(),
        "systematic_bias": bias_array.copy(),
    }
    return {"observations": observations, "diagnostics": diagnostics}
