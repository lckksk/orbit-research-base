"""Contract tests for empirical CRPS and energy score."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orbitforecast.evaluation.ensemble_scores import (
    empirical_crps,
    empirical_energy_score,
)


def _crps_reference(samples: np.ndarray, observed: float) -> float:
    total_first = sum(abs(float(x) - observed) for x in samples)
    total_pair = sum(
        abs(float(left) - float(right)) for left in samples for right in samples
    )
    size = len(samples)
    return total_first / size - total_pair / (2.0 * size * size)


def _energy_reference(samples: np.ndarray, observed: np.ndarray) -> float:
    size = samples.shape[0]
    first = sum(float(np.linalg.norm(x - observed)) for x in samples)
    pair = sum(
        float(np.linalg.norm(left - right)) for left in samples for right in samples
    )
    return first / size - pair / (2.0 * size * size)


def test_crps_matches_independent_double_loop_and_returns_per_batch_scores():
    samples = np.array([3.0, -1.0, 2.0, 2.0], dtype=np.float64)
    observed = 0.5
    expected = _crps_reference(samples, observed)
    actual = empirical_crps(samples, observed)
    assert isinstance(actual, float)
    assert math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-12)

    batch_samples = np.array([[3.0, -1.0, 2.0], [4.0, 4.0, 7.0]], dtype=np.float64)
    batch_observed = np.array([0.5, 5.0], dtype=np.float64)
    batch_actual = empirical_crps(batch_samples, batch_observed)
    batch_expected = np.array(
        [_crps_reference(row, target) for row, target in zip(batch_samples, batch_observed)]
    )
    assert batch_actual.shape == (2,)
    assert batch_actual.dtype == np.float64
    np.testing.assert_allclose(batch_actual, batch_expected, rtol=1e-11, atol=1e-12)


def test_energy_score_matches_independent_double_loop_and_d1_equals_crps():
    samples = np.array([[1.0, 2.0], [-2.0, 0.5], [3.0, -1.0]], dtype=np.float64)
    observed = np.array([0.25, 1.5], dtype=np.float64)
    expected = _energy_reference(samples, observed)
    actual = empirical_energy_score(samples, observed)
    assert isinstance(actual, float)
    assert math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-12)

    one_d = samples[:, :1]
    one_d_observed = observed[:1]
    np.testing.assert_allclose(
        empirical_energy_score(one_d, one_d_observed),
        empirical_crps(one_d[:, 0], float(one_d_observed[0])),
        rtol=1e-12,
        atol=1e-12,
    )


def test_s1_identical_and_repeated_samples_have_expected_limits():
    assert empirical_crps(np.array([4.0]), -2.0) == 6.0
    assert empirical_energy_score(np.array([[4.0, -1.0]]), np.array([1.0, 2.0])) == pytest.approx(
        math.sqrt(18.0)
    )
    repeated = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    assert empirical_crps(repeated, -1.0) == 3.0
    identical = np.repeat(np.array([[1.0, -2.0]], dtype=np.float64), 5, axis=0)
    assert empirical_energy_score(identical, np.array([3.0, -6.0])) == pytest.approx(math.sqrt(20.0))


def test_crps_permutation_translation_and_positive_scale_properties():
    samples = np.array([-3.0, 0.25, 4.0, 8.0], dtype=np.float64)
    observed = 1.5
    reference = empirical_crps(samples, observed)
    np.testing.assert_allclose(empirical_crps(samples[[2, 0, 3, 1]], observed), reference)
    shift = 11.0
    np.testing.assert_allclose(empirical_crps(samples + shift, observed + shift), reference)
    scale = 2.75
    np.testing.assert_allclose(
        empirical_crps(scale * samples, scale * observed), scale * reference,
        rtol=1e-12,
        atol=1e-12,
    )


def test_energy_permutation_translation_scale_and_orthogonal_rotation_properties():
    samples = np.array([[1.0, 2.0], [-2.0, 0.5], [3.0, -1.0], [0.25, 4.0]])
    observed = np.array([0.25, 1.5])
    reference = empirical_energy_score(samples, observed)
    np.testing.assert_allclose(empirical_energy_score(samples[[3, 0, 2, 1]], observed), reference)
    shift = np.array([10.0, -7.0])
    np.testing.assert_allclose(empirical_energy_score(samples + shift, observed + shift), reference)
    scale = 3.5
    np.testing.assert_allclose(
        empirical_energy_score(scale * samples, scale * observed), scale * reference,
        rtol=1e-12,
        atol=1e-12,
    )
    theta = 0.73
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    np.testing.assert_allclose(
        empirical_energy_score(samples @ rotation.T, rotation @ observed), reference,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("function", "samples", "observed"),
    [
        (empirical_crps, [1.0, 2.0], 1.0),
        (empirical_crps, np.array([True, False]), 1.0),
        (empirical_crps, np.array(["1.0"]), 1.0),
        (empirical_crps, np.array([1.0 + 0.0j]), 1.0),
        (empirical_crps, np.array([1.0], dtype=object), 1.0),
        (empirical_crps, np.array([np.nan]), 1.0),
        (empirical_crps, np.array([np.inf]), 1.0),
        (empirical_crps, np.empty((0,), dtype=np.float64), 1.0),
        (empirical_crps, np.ones((2, 0), dtype=np.float64), np.ones(2)),
        (empirical_crps, np.ones((1, 2, 1), dtype=np.float64), 1.0),
        (empirical_crps, np.ones((2, 2), dtype=np.float64), 1.0),
        (empirical_crps, np.ones((2, 2), dtype=np.float64), np.ones(1)),
        (empirical_energy_score, [[1.0, 2.0]], np.array([1.0, 2.0])),
        (empirical_energy_score, np.ones((2, 1), dtype=bool), np.ones(1)),
        (empirical_energy_score, np.array([[1.0, 2.0]], dtype=object), np.ones(2)),
        (empirical_energy_score, np.array([[1.0, np.nan]]), np.ones(2)),
        (empirical_energy_score, np.array([[1.0, np.inf]]), np.ones(2)),
        (empirical_energy_score, np.empty((0, 2), dtype=np.float64), np.ones(2)),
        (empirical_energy_score, np.ones((2, 0), dtype=np.float64), np.ones(0)),
        (empirical_energy_score, np.ones((2, 2, 0), dtype=np.float64), np.ones((2, 0))),
        (empirical_energy_score, np.ones((2, 2, 1), dtype=np.float64), np.ones(1)),
        (empirical_energy_score, np.ones((2, 2, 1), dtype=np.float64), np.ones((1, 1))),
    ],
)
def test_invalid_shapes_types_and_finite_values_are_rejected(function, samples, observed):
    with pytest.raises(ValueError):
        function(samples, observed)


@pytest.mark.parametrize("observed", [True, np.bool_(True), "1.0", 1.0 + 0.0j, np.nan, np.inf])
def test_unbatched_crps_rejects_invalid_scalar_observation_without_mutation(observed):
    samples = np.array([1.0, 2.0], dtype=np.float64)
    before = samples.copy()
    with pytest.raises(ValueError):
        empirical_crps(samples, observed)
    np.testing.assert_array_equal(samples, before)


@pytest.mark.parametrize(
    "observed",
    [
        [0.5, 1.5],
        np.array([True, False]),
        np.array(["0.5", "1.5"]),
        np.array([0.5 + 0.0j, 1.5 + 0.0j]),
        np.array([0.5, 1.5], dtype=object),
        np.array([np.nan, 1.5]),
        np.array([0.5, np.inf]),
    ],
)
def test_batched_observations_reject_invalid_type_and_finite_values(observed):
    with pytest.raises(ValueError):
        empirical_crps(np.ones((2, 3), dtype=np.float64), observed)
    with pytest.raises(ValueError):
        empirical_energy_score(np.ones((2, 3, 2), dtype=np.float64), observed)


def test_batch_and_observation_inputs_are_not_mutated():
    samples = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    observed = np.array([0.5, 10.0], dtype=np.float32)
    samples_before, observed_before = samples.copy(), observed.copy()
    empirical_crps(samples, observed)
    np.testing.assert_array_equal(samples, samples_before)
    np.testing.assert_array_equal(observed, observed_before)

    vectors = np.array([[[1.0, 2.0], [-1.0, 0.0]], [[3.0, 4.0], [5.0, 6.0]]])
    targets = np.array([[0.0, 1.0], [4.0, 5.0]])
    vectors_before, targets_before = vectors.copy(), targets.copy()
    empirical_energy_score(vectors, targets)
    np.testing.assert_array_equal(vectors, vectors_before)
    np.testing.assert_array_equal(targets, targets_before)


def test_large_ensemble_completes_and_returns_finite_scores():
    samples = np.linspace(-2.0, 2.0, 1024, dtype=np.float64)
    crps = empirical_crps(samples, 0.25)
    assert np.isfinite(crps)
    vectors = np.column_stack((samples, 0.5 * samples, -samples))
    energy = empirical_energy_score(vectors, np.array([0.25, 0.125, -0.25]))
    assert np.isfinite(energy)


def test_nonfinite_intermediate_is_explicit_error_not_nan_or_inf():
    extreme = np.array([np.finfo(np.float64).max, -np.finfo(np.float64).max])
    with pytest.raises(ValueError, match="non-finite"):
        empirical_crps(extreme, 0.0)
    with pytest.raises(ValueError, match="non-finite"):
        empirical_energy_score(extreme[:, None], np.array([0.0]))
