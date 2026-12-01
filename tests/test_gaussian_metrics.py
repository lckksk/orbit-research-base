"""Contract tests for the finite, exact-shape Gaussian evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orbitforecast.evaluation.gaussian_metrics import (
    gaussian_nll,
    interval_coverage,
    normalized_squared_error,
)


def test_gaussian_metrics_match_independent_diagonal_and_correlated_references():
    errors = np.array([1.5, -2.0, 0.25], dtype=np.float64)
    covariance = np.array(
        [[4.0, 0.5, -0.25], [0.5, 3.0, 0.75], [-0.25, 0.75, 2.0]],
        dtype=np.float64,
    )
    reference_quadratic = float(errors @ np.linalg.solve(covariance, errors))
    sign, reference_logdet = np.linalg.slogdet(covariance)
    assert sign > 0
    reference_nll = 0.5 * (3.0 * math.log(2.0 * math.pi) + reference_logdet + reference_quadratic)
    assert np.isclose(normalized_squared_error(errors, covariance), reference_quadratic, rtol=1e-11, atol=1e-11)
    assert np.isclose(gaussian_nll(errors, covariance), reference_nll, rtol=1e-11, atol=1e-11)

    batch_errors = np.array([[1.0, 0.0], [0.0, -2.0]], dtype=np.float64)
    batch_covariance = np.array([[[2.0, 0.0], [0.0, 8.0]], [[3.0, 1.0], [1.0, 2.0]]], dtype=np.float64)
    expected_q = np.array([
        row @ np.linalg.solve(matrix, row)
        for row, matrix in zip(batch_errors, batch_covariance)
    ])
    expected_nll = np.array([
        0.5 * (2.0 * math.log(2.0 * math.pi) + np.linalg.slogdet(matrix)[1] + q)
        for q, matrix in zip(expected_q, batch_covariance)
    ])
    actual_q = normalized_squared_error(batch_errors, batch_covariance)
    actual_nll = gaussian_nll(batch_errors, batch_covariance)
    assert actual_q.shape == (2,) and actual_q.dtype == np.float64
    assert actual_nll.shape == (2,) and actual_nll.dtype == np.float64
    assert np.allclose(actual_q, expected_q, rtol=1e-11, atol=1e-11)
    assert np.allclose(actual_nll, expected_nll, rtol=1e-11, atol=1e-11)


def test_interval_coverage_is_marginal_inclusive_and_returns_widths():
    observed = np.array([[0.0, 10.0], [2.0, 8.0], [3.0, 11.0]], dtype=np.float64)
    lower = np.array([[0.0, 9.0], [1.0, 8.0], [2.0, 10.0]], dtype=np.float64)
    upper = np.array([[1.0, 10.0], [2.0, 9.0], [3.0, 10.0]], dtype=np.float64)
    coverage, mean_width = interval_coverage(observed, lower, upper)
    np.testing.assert_allclose(coverage, [1.0, 2.0 / 3.0], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(mean_width, [1.0, 2.0 / 3.0], rtol=0.0, atol=1e-14)
    assert coverage.dtype == np.float64 and mean_width.dtype == np.float64


@pytest.mark.parametrize(
    ("err", "cov"),
    [
        ([[1.0]], np.eye(1)),  # lists are not the ndarray API
        (np.array([True]), np.eye(1)),
        (np.array(["1.0"]), np.eye(1)),
        (np.array([1.0 + 0.0j]), np.eye(1)),
        (np.array([], dtype=np.float64), np.empty((0, 0))),
        (np.ones((1, 1, 1)), np.eye(1)),
        (np.array([1.0]), np.empty((0, 0))),
        (np.array([1.0]), np.ones((1, 1, 1))),  # no batch broadcasting
        (np.ones((2, 1)), np.eye(1)),  # no batch covariance broadcasting
        (np.array([1.0], dtype=object), np.eye(1)),
        (np.array([np.nan]), np.eye(1)),
        (np.array([np.inf]), np.eye(1)),
        (np.array([1.0]), np.array([[np.nan]])),
        (np.array([1.0]), np.array([[np.inf]])),
    ],
)
def test_gaussian_metrics_reject_invalid_inputs(err, cov):
    with pytest.raises(ValueError):
        normalized_squared_error(err, cov)


def test_gaussian_metrics_reject_bad_covariance_without_mutating_inputs():
    err = np.array([1.0, -2.0], dtype=np.float32)
    cov = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.float32)
    err_before, cov_before = err.copy(), cov.copy()
    with pytest.raises(ValueError, match="symmetric"):
        normalized_squared_error(err, cov)
    np.testing.assert_array_equal(err, err_before)
    np.testing.assert_array_equal(cov, cov_before)

    with pytest.raises(ValueError, match="positive definite"):
        normalized_squared_error(np.array([1.0, 1.0]), np.array([[1.0, 1.0], [1.0, 1.0]]))
    with pytest.raises(ValueError, match="positive definite"):
        normalized_squared_error(np.array([1.0, 1.0]), np.array([[1.0, 2.0], [2.0, 1.0]]))

    batched_covariance = np.array(
        [np.eye(2), [[1.0, 2.0], [2.0, 1.0]]], dtype=np.float64
    )
    with pytest.raises(ValueError, match=r"cov\[1\]"):
        normalized_squared_error(np.ones((2, 2)), batched_covariance)

    # The finite input is valid as an array but its quadratic form cannot be
    # represented in float64; this must be an explicit failure, not inf/NaN.
    with pytest.raises(ValueError, match="non-finite"):
        normalized_squared_error(np.array([np.finfo(np.float64).max]), np.eye(1))


@pytest.mark.parametrize(
    ("observed", "lower", "upper"),
    [
        (np.array([1.0]), np.array([0.0]), np.array([2.0])),
        (np.ones((2, 1)), np.zeros((2, 1)), np.zeros((1, 1))),
        (np.ones((0, 1)), np.ones((0, 1)), np.ones((0, 1))),
        (np.ones((2, 1)), np.zeros((2, 1)), np.array([[2.0], [-1.0]])),
        (np.array([[np.nan]]), np.array([[0.0]]), np.array([[1.0]])),
        (np.array([["1.0"]]), np.array([[0.0]]), np.array([[1.0]])),
        (np.array([[1.0 + 0.0j]]), np.array([[0.0]]), np.array([[1.0]])),
        (np.array([[1.0]], dtype=object), np.array([[0.0]]), np.array([[1.0]])),
        (np.array([[1.0]]), np.array([[np.inf]]), np.array([[2.0]])),
        (np.ones((1, 1), dtype=bool), np.zeros((1, 1)), np.ones((1, 1))),
    ],
)
def test_interval_coverage_rejects_shape_type_finite_and_order_errors(observed, lower, upper):
    with pytest.raises(ValueError):
        interval_coverage(observed, lower, upper)


def test_interval_coverage_does_not_mutate_inputs():
    observed = np.array([[1.0, 2.0]], dtype=np.float64)
    lower = np.array([[0.0, 1.0]], dtype=np.float64)
    upper = np.array([[2.0, 3.0]], dtype=np.float64)
    snapshots = [item.copy() for item in (observed, lower, upper)]
    interval_coverage(observed, lower, upper)
    for actual, expected in zip((observed, lower, upper), snapshots):
        np.testing.assert_array_equal(actual, expected)
