import pandas as pd
import pytest

from mode_choice_lpmc.leakage import household_overlap


def make_leakage_dfs():
    test_df = pd.DataFrame(
        {
            "trip_id": [101, 102, 103, 104],
            "household_id": [1, 1, 2, 3],
        }
    )

    train_df = pd.DataFrame(
        {
            "trip_id": [201, 202],
            "household_id": [2, 9],
        }
    )

    return train_df, test_df


def test_household_overlap_counts_shared_households():
    train_df, test_df = make_leakage_dfs()

    result = household_overlap(train_df, test_df)

    assert result["n_test_households"] == 3
    assert result["n_shared_households"] == 1
    assert result["share_shared_households"] == pytest.approx(1 / 3)
    assert result["share_test_trips_from_shared"] == pytest.approx(1 / 4)


def test_household_overlap_no_shared_households():
    train_df, test_df = make_leakage_dfs()
    # Modify train_df to have no shared households with test_df
    train_df["household_id"] = [10, 11]

    result = household_overlap(train_df, test_df)

    assert result["n_test_households"] == 3
    assert result["n_shared_households"] == 0
    assert result["share_shared_households"] == 0.0
    assert result["share_test_trips_from_shared"] == 0.0


def test_household_overlap_all_households_shared():
    _, test_df = make_leakage_dfs()
    train_df = pd.DataFrame(
        {
            "trip_id": [201, 202, 203],
            "household_id": [1, 2, 3],
        }
    )

    result = household_overlap(train_df, test_df)

    assert result["n_test_households"] == 3
    assert result["n_shared_households"] == 3
    assert result["share_shared_households"] == pytest.approx(1.0)
    assert result["share_test_trips_from_shared"] == pytest.approx(1.0)


def test_household_overlap_allows_empty_train():
    train_df = pd.DataFrame(columns=["trip_id", "household_id"])
    test_df = pd.DataFrame(
        {
            "trip_id": [101, 102, 103, 104],
            "household_id": [1, 1, 2, 3],
        }
    )

    result = household_overlap(train_df, test_df)

    assert result["n_test_households"] == 3
    assert result["n_shared_households"] == 0
    assert result["share_shared_households"] == 0.0
    assert result["share_test_trips_from_shared"] == 0.0


def test_household_overlap_does_not_modify_inputs():
    train_df, test_df = make_leakage_dfs()
    train_df_copy = train_df.copy()
    test_df_copy = test_df.copy()

    household_overlap(train_df, test_df)

    pd.testing.assert_frame_equal(train_df, train_df_copy)
    pd.testing.assert_frame_equal(test_df, test_df_copy)


@pytest.mark.parametrize("side", ["train", "test"])
def test_household_overlap_rejects_missing_column(side):
    train_df, test_df = make_leakage_dfs()
    if side == "train":
        train_df = train_df.drop(columns=["household_id"])
    else:
        test_df = test_df.drop(columns=["household_id"])

    with pytest.raises(ValueError, match="household_id"):
        household_overlap(train_df, test_df)


@pytest.mark.parametrize("side", ["train", "test"])
def test_household_overlap_rejects_nan_household_id(side):
    train_df, test_df = make_leakage_dfs()
    if side == "train":
        train_df.loc[0, "household_id"] = float("nan")
    else:
        test_df.loc[0, "household_id"] = float("nan")

    with pytest.raises(ValueError, match="NaN"):
        household_overlap(train_df, test_df)


def test_household_overlap_rejects_empty_test():
    train_df, test_df = make_leakage_dfs()
    test_df = pd.DataFrame(columns=["trip_id", "household_id"])

    with pytest.raises(ValueError, match="test_df"):
        household_overlap(train_df, test_df)
