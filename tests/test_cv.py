import numpy as np
import pandas as pd
import pytest

from mode_choice_lpmc.cv import household_folds


def make_test_data():
    households = [
        (1, [4, 3, 1]),
        (2, [4, 4, 3]),
        (3, [1, 2, 1]),
        (4, [3, 3, 4]),
        (5, [2, 1, 2]),
        (6, [4, 4, 4]),
        (7, [3, 1, 3]),
        (8, [2, 4, 1]),
        (9, [4, 3, 4]),
        (10, [1, 1, 3]),
        (11, [2, 2, 1]),
        (12, [4, 3, 2]),
        (13, [3, 4, 3]),
        (14, [1, 2, 3]),
        (15, [4, 1, 4]),
        (16, [2, 3, 2]),
        (17, [3, 1, 4]),
        (18, [4, 4, 1]),
        (19, [1, 3, 2]),
        (20, [2, 4, 3]),
    ]

    rows = [
        (household_id, mode) for household_id, modes in households for mode in modes
    ]

    df = pd.DataFrame(rows, columns=["household_id", "travel_mode"])
    df.index = df.index + 100
    return df


def test_missing_household_id_raises_error():
    df = make_test_data()
    df_no_id = df.drop(columns="household_id")
    with pytest.raises(ValueError):
        household_folds(df_no_id)


def test_no_household_overlap_between_train_and_validation():
    df = make_test_data()
    splitter = household_folds(df)
    for train_idx, valid_idx in splitter:
        train_id = set(df.iloc[train_idx]["household_id"])
        valid_id = set(df.iloc[valid_idx]["household_id"])
        assert train_id.intersection(valid_id) == set()


@pytest.mark.parametrize("n_fold", [2, 3, 4, 5])
def test_number_of_folds_matches_n_splits(n_fold):
    df = make_test_data()
    splitter = household_folds(df, n_splits=n_fold)
    assert n_fold == len(splitter)


def test_each_row_is_validated_once():
    df = make_test_data()
    splitter = household_folds(df)
    validation_count = {trip_id: 0 for trip_id in range(len(df))}
    for _, valid_idx in splitter:
        for i in valid_idx:
            validation_count[i] += 1
    assert all(value == 1 for value in validation_count.values())


def test_splits_are_reproducible():
    df = make_test_data()
    splitter_1 = household_folds(df)
    splitter_2 = household_folds(df)

    assert len(splitter_1) == len(splitter_2)

    for i in range(len(splitter_1)):
        assert np.array_equal(splitter_1[i][0], splitter_2[i][0])
        assert np.array_equal(splitter_1[i][1], splitter_2[i][1])
