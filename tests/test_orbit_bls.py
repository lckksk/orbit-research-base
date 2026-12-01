"""Focused contract tests for callback-driven nonlinear orbit BLS."""

from __future__ import annotations

import numpy as np
import pytest

from orbitforecast.evaluation.orbit_bls import fit_orbit_bls
from orbitforecast.evaluation.batch_least_squares import batch_linear_estimate
from orbitforecast.infrastructure.position_observations import build_position_observations


def _linear_case():
    times = np.array([0.0, 40.0, 125.0, 300.0, 600.0], dtype=np.float64)
    state = np.array([7.0e6, -2.0e6, 3.0e6, 1100.0, -1800.0, 2500.0], dtype=np.float64)
    truth = np.column_stack((state[:3] + times[:, None] * state[3:], np.tile(state[3:], (times.size, 1))))
    available = np.array([False, True, True, False, True], dtype=bool)
    package = build_position_observations(
        times,
        truth,
        np.zeros((times.size, 3), dtype=np.float64),
        np.zeros((times.size, 3), dtype=np.float64),
        available,
        epoch_tai_jd=(2459000.0, 0.25),
    )
    observations = package["observations"]
    selected = int(np.count_nonzero(available))
    rows = 3 * selected
    covariance = np.eye(rows, dtype=np.float64)
    covariance += 0.02 * (np.ones((rows, rows), dtype=np.float64) - np.eye(rows))
    return observations, state, covariance


def test_linear_callback_matches_042_and_keeps_first_epoch() -> None:
    observations, truth, covariance = _linear_case()
    calls = []

    def predict(state, selected_times):
        calls.append((state.copy(), selected_times.copy()))
        return state[:3] + selected_times[:, None] * state[3:]

    result = fit_orbit_bls(
        observations,
        truth + np.array([100.0, -150.0, 80.0, 0.1, -0.15, 0.08]),
        covariance,
        np.array([1.0e6] * 3 + [1.0e3] * 3),
        predict,
    )
    np.testing.assert_allclose(result["mean"], truth, rtol=0.0, atol=2.0e-7)
    np.testing.assert_allclose(result["residual"], 0.0, rtol=0.0, atol=2.0e-7)
    assert result["weighted_squared_error"] == pytest.approx(0.0, abs=1.0e-12)
    assert result["rank"] == 6
    assert result["nfev"] >= 1
    assert all(call[1][0] == 40.0 for call in calls)
    assert all(call[1][-1] == 600.0 for call in calls)
    selected_times = observations["times"][observations["available"]]
    design = np.vstack([np.hstack((np.eye(3), time * np.eye(3))) for time in selected_times])
    reference = batch_linear_estimate(
        design,
        observations["values"][observations["available"]].reshape(-1),
        covariance,
        np.array([1.0e6] * 3 + [1.0e3] * 3),
    )
    np.testing.assert_allclose(result["covariance"], reference["covariance"], rtol=1.0e-5, atol=1.0e-9)


def test_callback_receives_private_arrays_and_diagnostics_are_not_accepted() -> None:
    observations, truth, covariance = _linear_case()
    original_times = observations["times"].copy()

    def mutating_predict(state, selected_times):
        state[:] = 0.0
        selected_times[:] = -999.0
        # This callback is intentionally unusable after mutation; it returns
        # a deterministic result from the copied arguments only.
        return truth[:3] + original_times[observations["available"]][:, None] * truth[3:]

    # The callback's private-array mutation must not mutate observations, even
    # though the deliberately wrong prediction makes optimization fail.
    with pytest.raises(RuntimeError):
        fit_orbit_bls(observations, truth, covariance, np.ones(6), mutating_predict, max_nfev=1)
    np.testing.assert_array_equal(observations["times"], original_times)

    poisoned = dict(observations)
    poisoned["diagnostics"] = {"truth_states": truth}
    with pytest.raises(ValueError):
        fit_orbit_bls(poisoned, truth, covariance, np.ones(6), lambda x, t: np.zeros((t.size, 3)))


@pytest.mark.parametrize(
    "mutator",
    [
        lambda obs: obs.update(center="Moon"),
        lambda obs: obs.update(values=np.full_like(obs["values"], np.nan)),
        lambda obs: obs.update(available=np.array([True, False, False, False, True], dtype=bool)),
    ],
)
def test_invalid_observation_contract_is_value_error(mutator) -> None:
    observations, truth, covariance = _linear_case()
    bad = {key: (value.copy() if isinstance(value, np.ndarray) else value) for key, value in observations.items()}
    mutator(bad)
    with pytest.raises(ValueError):
        fit_orbit_bls(bad, truth, covariance, np.ones(6), lambda x, t: np.zeros((t.size, 3)))


def test_callback_output_and_nonconvergence_are_not_successes() -> None:
    observations, truth, covariance = _linear_case()

    def bad_shape(state, selected_times):
        return np.zeros((selected_times.size, 2), dtype=np.float64)

    with pytest.raises(ValueError):
        fit_orbit_bls(observations, truth, covariance, np.ones(6), bad_shape)

    def valid(state, selected_times):
        return state[:3] + selected_times[:, None] * state[3:]

    with pytest.raises(RuntimeError):
        fit_orbit_bls(
            observations,
            truth + np.array([100.0, -150.0, 80.0, 0.1, -0.15, 0.08]),
            covariance,
            np.array([1.0e6] * 3 + [1.0e3] * 3),
            valid,
            max_nfev=1,
        )
