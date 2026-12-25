from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mode_choice_lpmc.data import load_lpmc
from mode_choice_lpmc.mnl import build_utilities, estimate_mnl, predict_probabilities
from mode_choice_lpmc.split import split_by_year

LPMC_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "lpmc.dat"


def test_build_utilities_returns_all_four_modes():
    utilities = build_utilities()
    assert utilities.keys() == {1, 2, 3, 4}


TRUE_PARAMETERS = {
    "asc_cycle": -1.5,
    "asc_pt": -0.5,
    "asc_drive": -1.0,
    "b_time_walk": -4.0,
    "b_time_cycle": -3.0,
    "b_time_drive": -2.0,
    "b_pt_access": -3.5,
    "b_pt_rail": -1.5,
    "b_pt_bus": -2.0,
    "b_pt_int": -2.5,
    "b_cost": -0.4,
}


def make_synthetic_lpmc(n_trips=20_000, seed=42):
    """Simulate LPMC-like trips whose choices follow TRUE_PARAMETERS exactly."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "dur_walking": rng.uniform(0.1, 1.5, n_trips),
            "dur_cycling": rng.uniform(0.05, 0.8, n_trips),
            "dur_driving": rng.uniform(0.05, 0.8, n_trips),
            "dur_pt_access": rng.uniform(0.0, 0.4, n_trips),
            "dur_pt_rail": rng.uniform(0.0, 0.6, n_trips),
            "dur_pt_bus": rng.uniform(0.0, 0.6, n_trips),
            "dur_pt_int": rng.uniform(0.0, 0.3, n_trips),
            "cost_transit": rng.uniform(0.0, 6.0, n_trips),
            "cost_driving_fuel": rng.uniform(0.0, 5.0, n_trips),
            "cost_driving_ccharge": rng.choice([0.0, 11.5], n_trips, p=[0.8, 0.2]),
        }
    )

    p = TRUE_PARAMETERS
    v_walk = p["b_time_walk"] * df["dur_walking"]
    v_cycle = p["asc_cycle"] + p["b_time_cycle"] * df["dur_cycling"]
    v_pt = (
        p["asc_pt"]
        + p["b_pt_access"] * df["dur_pt_access"]
        + p["b_pt_rail"] * df["dur_pt_rail"]
        + p["b_pt_bus"] * df["dur_pt_bus"]
        + p["b_pt_int"] * df["dur_pt_int"]
        + p["b_cost"] * df["cost_transit"]
    )
    v_drive = (
        p["asc_drive"]
        + p["b_time_drive"] * df["dur_driving"]
        + p["b_cost"] * (df["cost_driving_fuel"] + df["cost_driving_ccharge"])
    )
    utilities = np.column_stack([v_walk, v_cycle, v_pt, v_drive])

    # Adding i.i.d. Gumbel errors and taking the best alternative draws
    # choices exactly from the logit model. Column 0 is code 1 (walk), etc.
    noisy = utilities + rng.gumbel(size=utilities.shape)
    df["travel_mode"] = noisy.argmax(axis=1) + 1
    return df


def test_estimate_mnl_recovers_true_parameters(tmp_path, monkeypatch):
    # Biogeme writes its report files into the working directory.
    monkeypatch.chdir(tmp_path)
    df = make_synthetic_lpmc()

    results = estimate_mnl(df, model_name="recovery_test")
    estimates = results.get_beta_values()

    assert estimates.keys() == TRUE_PARAMETERS.keys()
    for name, true_value in TRUE_PARAMETERS.items():
        assert estimates[name] == pytest.approx(true_value, rel=0.15, abs=0.1), name


def test_estimate_mnl_does_not_modify_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = make_synthetic_lpmc(n_trips=2_000)
    snapshot = df.copy(deep=True)

    estimate_mnl(df, model_name="mutation_test")

    pd.testing.assert_frame_equal(df, snapshot)


EXPECTED_NEGATIVE = [
    "b_time_walk",
    "b_time_cycle",
    "b_time_drive",
    "b_pt_access",
    "b_pt_rail",
    "b_pt_bus",
    "b_pt_int",
    "b_cost",
]


@pytest.fixture(scope="module")
def mnl_v1_estimates(tmp_path_factory):
    """Estimate the v1 model once on the real training years (1-2)."""
    df = load_lpmc(LPMC_PATH)
    train_df, _ = split_by_year(df, train_years=[1, 2], test_years=[3])
    # Biogeme writes report files into the working directory.
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path_factory.mktemp("biogeme"))
        results = estimate_mnl(train_df, model_name="mnl_v1")
    return results.get_beta_values()


@pytest.mark.skipif(not LPMC_PATH.exists(), reason="lpmc.dat not found")
@pytest.mark.parametrize("beta_name", EXPECTED_NEGATIVE)
def test_mnl_v1_coefficients_have_expected_signs(mnl_v1_estimates, beta_name):
    value = mnl_v1_estimates[beta_name]
    assert value < 0, f"{beta_name} = {value:.4f}, expected negative"


def make_tiny_trips():
    """Two trips with every column build_utilities uses.

    The index is deliberately non-default and out of order, so a function
    that loses or reorders it shows up in tests.
    """
    return pd.DataFrame(
        {
            "dur_walking": [0.50, 1.20],
            "dur_cycling": [0.20, 0.40],
            "dur_driving": [0.15, 0.30],
            "dur_pt_access": [0.10, 0.05],
            "dur_pt_rail": [0.00, 0.40],
            "dur_pt_bus": [0.25, 0.00],
            "dur_pt_int": [0.00, 0.10],
            "cost_transit": [1.75, 2.80],
            "cost_driving_fuel": [0.60, 1.40],
            "cost_driving_ccharge": [0.00, 11.50],
        },
        index=pd.Index([1003, 1001], name="trip_id"),
    )


def zero_betas():
    """Return a dict of all-zero betas for the v1 model."""
    return {name: 0.0 for name in TRUE_PARAMETERS}


def test_predict_equal_probabilities_when_betas_are_zero():
    trips = make_tiny_trips()
    zero_beta_dict = zero_betas()
    probs = predict_probabilities(trips, zero_beta_dict)
    expected_probs = pd.DataFrame(
        {
            1: [0.25, 0.25],
            2: [0.25, 0.25],
            3: [0.25, 0.25],
            4: [0.25, 0.25],
        },
        index=trips.index,
    )
    pd.testing.assert_frame_equal(probs, expected_probs)


def test_predict_drive_constant_doubles_drive_odds():
    trips = make_tiny_trips()
    nonzero_betas = zero_betas()
    nonzero_betas["asc_drive"] = np.log(2)
    probs = predict_probabilities(trips, nonzero_betas)
    # exp(ln 2) = 2 for drive and exp(0) = 1 for the others, so 2/5 and 1/5.
    expected_probs = pd.DataFrame(
        {
            1: [1 / 5, 1 / 5],
            2: [1 / 5, 1 / 5],
            3: [1 / 5, 1 / 5],
            4: [2 / 5, 2 / 5],
        },
        index=trips.index,
    )
    pd.testing.assert_frame_equal(probs, expected_probs)


def test_predict_keeps_index_and_mode_columns():
    trips = make_tiny_trips()
    zero_betas_dict = zero_betas()
    probs = predict_probabilities(trips, zero_betas_dict)
    pd.testing.assert_index_equal(trips.index, probs.index)
    pd.testing.assert_index_equal(probs.columns, pd.Index([1, 2, 3, 4]))


def test_predict_does_not_change_input():
    trips = make_tiny_trips()
    trips_snapshot = trips.copy()
    betas = zero_betas()
    predict_probabilities(trips, betas)
    pd.testing.assert_frame_equal(trips, trips_snapshot)


def test_predict_gives_each_trip_its_own_probabilities():
    trips = make_tiny_trips()
    trips["dur_walking"] = [1.0, 2.0]
    non_zero_betas = zero_betas()
    non_zero_betas["b_time_walk"] = -np.log(2)
    probs = predict_probabilities(trips, non_zero_betas)
    expected_probs = pd.DataFrame(
        {
            1: [1 / 7, 1 / 13],
            2: [2 / 7, 4 / 13],
            3: [2 / 7, 4 / 13],
            4: [2 / 7, 4 / 13],
        },
        index=trips.index,
    )
    pd.testing.assert_frame_equal(probs, expected_probs)
