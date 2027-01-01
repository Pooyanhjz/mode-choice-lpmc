import pandas as pd
import pytest
from test_mnl import make_synthetic_lpmc, make_tiny_trips

from mode_choice_lpmc.forest import BASE_FEATURES, fit_forest, predict_forest

forbidden_column = ["trip_id", "household_id", "person_n", "trip_n", "travel_mode"]


@pytest.mark.parametrize("var", forbidden_column)
def test_fit_rejects_forbidden_features(var):
    df = make_synthetic_lpmc(n_trips=100, seed=42)
    if var not in df.columns:
        df[var] = 1
    with pytest.raises(ValueError, match=var):
        fit_forest(df, features=BASE_FEATURES + [var], random_state=42)


def test_predict_keeps_index_and_columns():
    train_df = make_synthetic_lpmc(n_trips=1000)
    model = fit_forest(
        train_df=train_df, features=BASE_FEATURES, n_estimators=10, random_state=42
    )
    test_df = make_tiny_trips()
    probs = predict_forest(model=model, test_df=test_df)
    pd.testing.assert_index_equal(test_df.index, probs.index)
    assert list(probs.columns) == [1, 2, 3, 4]


def test_predict_includes_unseen_mode():
    train_df = make_synthetic_lpmc(n_trips=1000)
    train_df_no_cycle = train_df[train_df["travel_mode"] != 2]
    model = fit_forest(
        train_df=train_df_no_cycle,
        features=BASE_FEATURES,
        n_estimators=10,
        random_state=42,
    )
    test_df = make_tiny_trips()
    probs = predict_forest(model=model, test_df=test_df)
    assert list(probs.columns) == [1, 2, 3, 4]
    assert (probs[2] == 0).all()
