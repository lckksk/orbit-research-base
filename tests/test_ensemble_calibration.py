"""Contract and directional tests for per-time Gaussian ensemble calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import binom, chi2

from orbitforecast.evaluation.ensemble_calibration import summarize_gaussian_ensemble


def _case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    errors = np.array(
        [
            [[1.0, -2.0], [0.5, 1.0], [4.0, -1.0]],
            [[-2.0, 3.0], [np.nan, np.nan], [1.0, 2.0]],
            [[0.25, 1.5], [2.0, 0.0], [np.nan, np.nan]],
            [[np.nan, np.nan], [3.0, -1.0], [2.0, 4.0]],
        ],
        dtype=np.float64,
    )
    base = np.array([[4.0, 1.2], [1.2, 9.0]], dtype=np.float64)
    covariances = np.repeat(base[None, None, :, :], errors.shape[0], axis=0)
    covariances = np.repeat(covariances, errors.shape[1], axis=1)
    covariances[1, 2] = np.array([[3.0, -0.4], [-0.4, 5.0]])
    covariances[2, 1] = np.array([[2.5, 0.7], [0.7, 4.5]])
    valid = np.array(
        [[True, True, True], [True, False, True], [True, True, False], [False, True, True]],
        dtype=bool,
    )
    return errors, covariances, valid


def test_mixed_missing_times_match_independent_per_time_formulas():
    errors, covariances, valid = _case()
    result = summarize_gaussian_ensemble(errors, covariances, valid)

    expected_count = np.array([3, 3, 3], dtype=np.int64)
    np.testing.assert_array_equal(result["count"], expected_count)
    for time_index in range(3):
        selected = valid[:, time_index]
        expected_squared = np.array(
            [
                error @ np.linalg.solve(cov, error)
                for error, cov in zip(errors[selected, time_index], covariances[selected, time_index])
            ],
            dtype=np.float64,
        )
        expected_nll = np.array(
            [
                0.5
                * (
                    2.0 * math.log(2.0 * math.pi)
                    + np.linalg.slogdet(cov)[1]
                    + squared
                )
                for cov, squared in zip(
                    covariances[selected, time_index], expected_squared
                )
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(
            result["squared_error"][selected, time_index],
            expected_squared,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            result["nll"][selected, time_index], expected_nll, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            result["mean_squared_error"][time_index], np.mean(expected_squared), rtol=1e-12
        )
        np.testing.assert_allclose(
            result["mean_nll"][time_index], np.mean(expected_nll), rtol=1e-12
        )
        threshold = chi2.ppf(0.95, 2)
        assert result["coverage"][time_index] == pytest.approx(
            np.mean(expected_squared <= threshold)
        )

    assert np.isnan(result["squared_error"][1, 1])
    assert np.isnan(result["nll"][3, 0])


def test_n1_t1_d1_and_all_missing_boundaries():
    errors = np.array([[[2.0]]], dtype=np.float64)
    covariance = np.array([[[[4.0]]]], dtype=np.float64)
    valid = np.array([[True]], dtype=bool)
    result = summarize_gaussian_ensemble(errors, covariance, valid)
    assert result["squared_error"].shape == (1, 1)
    assert result["squared_error"][0, 0] == pytest.approx(1.0)
    assert result["coverage"][0] == 1.0
    np.testing.assert_allclose(result["mean_bounds"][0], chi2.ppf([0.005, 0.995], 1))
    np.testing.assert_allclose(
        result["coverage_count_bounds"][0], binom.ppf([0.005, 0.995], 1, 0.95)
    )

    missing_errors = np.array([[[np.nan], [np.nan]]], dtype=np.float64)
    missing_covariance = np.full((1, 2, 1, 1), np.nan, dtype=np.float64)
    empty = summarize_gaussian_ensemble(
        missing_errors, missing_covariance, np.zeros((1, 2), dtype=bool)
    )
    np.testing.assert_array_equal(empty["count"], np.zeros(2, dtype=np.int64))
    for key in (
        "mean_squared_error",
        "mean_nll",
        "coverage",
        "mean_bounds",
        "coverage_count_bounds",
    ):
        assert np.isnan(empty[key]).all(), key


def test_intervals_are_per_time_and_use_only_count_times_dimension():
    errors, covariances, valid = _case()
    # Make the first time column identical to the second in both count and
    # data.  Its bounds must still be computed independently, with df=count*d.
    errors[:, 1] = errors[:, 0]
    covariances[:, 1] = covariances[:, 0]
    valid[:, 1] = valid[:, 0]
    result = summarize_gaussian_ensemble(errors, covariances, valid, probability=0.8, alpha=0.2)
    expected_mean = chi2.ppf([0.1, 0.9], 3 * 2) / 3.0
    expected_count = binom.ppf([0.1, 0.9], 3, 0.8)
    np.testing.assert_allclose(result["mean_bounds"][0], expected_mean)
    np.testing.assert_allclose(result["mean_bounds"][1], expected_mean)
    np.testing.assert_allclose(result["coverage_count_bounds"][0], expected_count)
    np.testing.assert_allclose(result["coverage_count_bounds"][1], expected_count)

    # Adding rows at another time cannot alter the first time's interval.
    expanded_errors = np.concatenate((errors, np.zeros((20, 3, 2))), axis=0)
    expanded_covariances = np.concatenate(
        (covariances, np.repeat(np.eye(2)[None, None, :, :], 20 * 3, axis=0).reshape(20, 3, 2, 2)),
        axis=0,
    )
    expanded_valid = np.concatenate((valid, np.ones((20, 3), dtype=bool)), axis=0)
    expanded_valid[valid.shape[0] :] = True
    expanded_valid[valid.shape[0] :, 0] = False
    expanded = summarize_gaussian_ensemble(expanded_errors, expanded_covariances, expanded_valid, alpha=0.2)
    np.testing.assert_allclose(expanded["mean_bounds"][0], chi2.ppf([0.1, 0.9], 3 * 2) / 3.0)


def test_correlated_covariance_is_not_reduced_to_diagonal_and_invalid_is_not_zero_counted():
    errors = np.array([[[1.0, 1.0], [np.nan, np.nan]]], dtype=np.float64)
    covariances = np.array([[[[2.0, 1.0], [1.0, 2.0]], [[np.nan, np.nan], [np.nan, np.nan]]]])
    valid = np.array([[True, False]], dtype=bool)
    result = summarize_gaussian_ensemble(errors, covariances, valid)
    assert result["squared_error"][0, 0] == pytest.approx(2.0 / 3.0)
    assert result["count"][1] == 0

    diagonal_only = np.array([[[[2.0, 0.0], [0.0, 2.0]], [[np.nan, np.nan], [np.nan, np.nan]]]])
    diagonal_result = summarize_gaussian_ensemble(errors, diagonal_only, valid)
    assert diagonal_result["squared_error"][0, 0] != pytest.approx(
        result["squared_error"][0, 0]
    )


@pytest.mark.parametrize(
    ("errors", "covariances", "valid"),
    [
        (np.ones((2, 2)), np.ones((2, 2, 2, 2)), np.ones((2, 2), dtype=bool)),
        (np.ones((1, 1, 2)), np.ones((1, 1, 2, 2)), np.ones((1, 1))),
        (np.ones((1, 1, 2)), np.ones((1, 1, 2, 2)), np.ones((1, 1), dtype=bool)),
        (np.ones((1, 1, 2), dtype=bool), np.ones((1, 1, 2, 2)), np.ones((1, 1), dtype=bool)),
        (np.ones((1, 1, 2)), np.ones((1, 1, 2, 2), dtype=bool), np.ones((1, 1), dtype=bool)),
        (np.ones((1, 1, 2)), np.ones((1, 1, 2, 2)), np.ones((1, 1), dtype=bool)),
    ],
)
def test_bad_shape_or_dtype_is_rejected(errors, covariances, valid):
    with pytest.raises(ValueError):
        summarize_gaussian_ensemble(errors, covariances, valid)


@pytest.mark.parametrize("name", ["probability", "alpha"])
@pytest.mark.parametrize("value", [True, np.bool_(False), 0.0, 1.0, np.nan, np.inf, "0.5", np.array(0.5)])
def test_probability_controls_reject_invalid_scalars(name, value):
    errors, covariances, valid = _case()
    kwargs = {name: value}
    with pytest.raises(ValueError):
        summarize_gaussian_ensemble(errors, covariances, valid, **kwargs)


def test_valid_entries_require_finite_errors_and_spd_covariance_but_missing_nan_is_skipped():
    errors, covariances, valid = _case()
    errors = errors.copy()
    errors[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        summarize_gaussian_ensemble(errors, covariances, valid)

    errors, covariances, valid = _case()
    covariances = covariances.copy()
    covariances[0, 0] = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError):
        summarize_gaussian_ensemble(errors, covariances, valid)

    errors, covariances, valid = _case()
    errors[0, 1] = np.array([np.nan, np.nan])
    covariances[0, 1] = np.nan
    valid[0, 1] = False
    result = summarize_gaussian_ensemble(errors, covariances, valid)
    assert result["count"][1] == 2

    errors[0, 1] = np.array([np.inf, -np.inf])
    covariances[0, 1] = np.array([[np.inf, 0.0], [0.0, np.inf]])
    result = summarize_gaussian_ensemble(errors, covariances, valid)
    assert result["count"][1] == 2


def test_inputs_and_outputs_are_independent_and_not_shared():
    errors, covariances, valid = _case()
    snapshots = [errors.copy(), covariances.copy(), valid.copy()]
    result = summarize_gaussian_ensemble(errors, covariances, valid)
    for actual, before in zip((errors, covariances, valid), snapshots):
        np.testing.assert_array_equal(actual, before)
    for key, value in result.items():
        assert type(value) is np.ndarray
        assert not np.shares_memory(value, errors)
        assert not np.shares_memory(value, covariances)
        assert not np.shares_memory(value, valid)
    result["squared_error"][0, 0] = -123.0
    assert errors[0, 0, 0] == 1.0
