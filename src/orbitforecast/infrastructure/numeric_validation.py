"""Narrow pre-coercion boolean rejection for TASK-20260908-013 inputs."""

from __future__ import annotations

import numpy as np


def reject_boolean_input(value, name: str) -> None:
    """Reject bool scalars/arrays before callers numerically coerce ``value``.

    Object arrays are inspected because ``astype(float)`` would otherwise turn
    their still-explicit Python/NumPy booleans into zero or one.  This helper
    intentionally does not infer a caller's original type after it has already
    supplied an ordinary numeric float array.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must not be boolean")
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.bool_):
            raise ValueError(f"{name} must not have boolean dtype")
        if value.dtype == object and any(
            isinstance(item, (bool, np.bool_)) for item in value.flat
        ):
            raise ValueError(f"{name} object array must not contain booleans")
