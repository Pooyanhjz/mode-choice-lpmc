import numpy as np
import pandas as pd
import pytest

from mode_choice_lpmc.evaluate import compute_metrics


def make_example():
    """Three trips, two alternatives (codes 1 and 2).

    trip  P(1)  P(2)  chosen
    a     0.8   0.2   1
    b     0.4   0.6   1
    c     0.3   0.7   2
    """
    trips = pd.Index(["a", "b", "c"], name="trip")
    probs = pd.DataFrame({1: [0.8, 0.4, 0.3], 2: [0.2, 0.6, 0.7]}, index=trips)
    choices = pd.Series([1, 1, 2], index=trips, name="chosen")
    return probs, choices


def test_accuracy():
    probs, choices = make_example()
    metrics = compute_metrics(probs, choices)
    assert metrics["accuracy"] == pytest.approx(2 / 3)


def test_log_loss():
    probs, choices = make_example()
    metrics = compute_metrics(probs, choices)
    expected_log_loss = -(np.log(0.8) + np.log(0.4) + np.log(0.7)) / 3
    assert metrics["log_loss"] == pytest.approx(expected_log_loss)


def test_shares_pred():
    probs, choices = make_example()
    metrics = compute_metrics(probs, choices)
    assert metrics["shares_pred"][1] == pytest.approx(0.5)
    assert metrics["shares_pred"][2] == pytest.approx(0.5)


def test_shares_observed():
    probs, choices = make_example()
    metrics = compute_metrics(probs, choices)
    assert metrics["shares_obs"][1] == pytest.approx(2 / 3)
    assert metrics["shares_obs"][2] == pytest.approx(1 / 3)


def test_unchanged_input():
    probs, choices = make_example()
    snapshot_probs = probs.copy()
    snapshot_choices = choices.copy()
    compute_metrics(probs, choices)
    pd.testing.assert_frame_equal(probs, snapshot_probs)
    pd.testing.assert_series_equal(choices, snapshot_choices)


def test_eps():
    index = pd.Index(["a", "b"], name="trip")
    # Trip a chose alternative 2, which the model gave probability 0.
    probs = pd.DataFrame({1: [1.0, 0.5], 2: [0.0, 0.5]}, index=index)
    choices = pd.Series([2, 1], index=index, name="chosen")
    eps = 1e-15

    log_loss = compute_metrics(probs, choices, eps=eps)["log_loss"]

    assert np.isfinite(log_loss)
    assert log_loss == pytest.approx(-(np.log(eps) + np.log(0.5)) / 2)


def _nan_in_probs():
    probs, choices = make_example()
    probs.loc["a", 1] = np.nan
    return probs, choices


def _nan_in_choices():
    probs, choices = make_example()
    choices.iloc[0] = np.nan
    return probs, choices


def _length_mismatch():
    probs, choices = make_example()
    return probs.iloc[:-1], choices


def _index_label_mismatch():
    # Same length, so pandas would not complain on its own.
    probs, choices = make_example()
    choices.index = pd.Index(["a", "b", "x"], name="trip")
    return probs, choices


def _unknown_choice_code():
    probs, choices = make_example()
    choices.iloc[0] = 999
    return probs, choices


def _rows_not_sum_to_one():
    probs, choices = make_example()
    probs.loc["a", 1] = 0.5
    probs.loc["a", 2] = 0.6
    return probs, choices


@pytest.mark.parametrize(
    "make_invalid_input",
    [
        _nan_in_probs,
        _nan_in_choices,
        _length_mismatch,
        _index_label_mismatch,
        _unknown_choice_code,
        _rows_not_sum_to_one,
    ],
    ids=[
        "nan_in_probs",
        "nan_in_choices",
        "length_mismatch",
        "index_label_mismatch",
        "unknown_choice_code",
        "rows_not_sum_to_one",
    ],
)
def test_invalid_input(make_invalid_input):
    probs, choices = make_invalid_input()
    with pytest.raises(ValueError):
        compute_metrics(probs, choices)


def test_unobserved_choice():
    probs, choices = make_example()
    choices.loc["c"] = 1
    metrics = compute_metrics(probs, choices)
    assert metrics["shares_obs"][2] == pytest.approx(0.0)
    assert metrics["shares_obs"][1] == pytest.approx(1.0)
