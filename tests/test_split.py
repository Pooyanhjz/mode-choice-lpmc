import numpy as np
import pandas as pd
import pytest

from mode_choice_lpmc.split import split_by_year


def make_split_df():
    return pd.DataFrame(
        {
            "trip_id": [101, 102, 103, 104, 105, 106, 107, 108],
            "household_id": [10, 20, 10, 30, 40, 50, 60, 70],
            "survey_year": [1, 1, 2, 2, 3, 3, 4, 4],
        },
        index=[10, 20, 30, 40, 50, 60, 70, 80],
    )


def test_split_by_year_train_contains_only_train_years():
    df = make_split_df()
    train_years = [1, 2]
    test_years = [3]

    train_df, _ = split_by_year(df, train_years, test_years)

    assert set(train_df["survey_year"].unique()) == set(train_years)


def test_split_by_year_test_contains_only_test_years():
    df = make_split_df()
    train_years = [1, 2]
    test_years = [3]

    _, test_df = split_by_year(df, train_years, test_years)

    assert set(test_df["survey_year"].unique()) == set(test_years)


def test_split_by_year_frames_share_no_rows():
    df = make_split_df()
    train_years = [1, 2]
    test_years = [3]

    train_df, test_df = split_by_year(df, train_years, test_years)

    shared_trip_ids = set(train_df["trip_id"]) & set(test_df["trip_id"])

    assert not shared_trip_ids


def test_split_by_year_row_counts_add_up():
    df = make_split_df()
    train_years = [1, 2]
    test_years = [3]

    train_df, test_df = split_by_year(df, train_years, test_years)

    requested_years = train_years + test_years
    expected_rows = df["survey_year"].isin(requested_years).sum()

    assert len(train_df) + len(test_df) == expected_rows


def test_split_by_year_drops_unrequested_years():
    df = make_split_df()
    train_years = [1]
    test_years = [3]

    train_df, test_df = split_by_year(df, train_years, test_years)

    all_output_years = (
        set(train_df["survey_year"].unique())
        | set(test_df["survey_year"].unique())
    )

    assert all_output_years == {1, 3}
    assert not train_df["survey_year"].isin([2, 4]).any()
    assert not test_df["survey_year"].isin([2, 4]).any()


def test_split_by_year_preserves_index():
    df = make_split_df()
    train_years = [1, 2]
    test_years = [3]

    train_df, test_df = split_by_year(df, train_years, test_years)

    expected_train_index = df.loc[
        df["survey_year"].isin(train_years)
    ].index

    expected_test_index = df.loc[
        df["survey_year"].isin(test_years)
    ].index

    pd.testing.assert_index_equal(train_df.index, expected_train_index)
    pd.testing.assert_index_equal(test_df.index, expected_test_index)


def test_split_by_year_does_not_modify_input_frame():
    df = make_split_df()
    snapshot = df.copy(deep=True)

    train_years = [1, 2]
    test_years = [3]

    split_by_year(df, train_years, test_years)

    pd.testing.assert_frame_equal(df, snapshot)


def test_split_by_year_does_not_modify_year_lists():
    df = make_split_df()
    train_years = [2, 1]
    test_years = [4, 3]

    original_train_years = train_years.copy()
    original_test_years = test_years.copy()

    split_by_year(df, train_years, test_years)

    assert train_years == original_train_years
    assert test_years == original_test_years


def test_split_by_year_ignores_duplicate_years():
    df = make_split_df()

    train_years_with_duplicates = [1, 1, 2]
    test_years_with_duplicates = [3, 3]

    train_years = [1, 2]
    test_years = [3]

    train_with_duplicates, test_with_duplicates = split_by_year(
        df, train_years_with_duplicates, test_years_with_duplicates
    )

    train_without_duplicates, test_without_duplicates = split_by_year(
        df, train_years, test_years
    )

    pd.testing.assert_frame_equal(train_with_duplicates, train_without_duplicates)
    pd.testing.assert_frame_equal(test_with_duplicates, test_without_duplicates)


def test_split_by_year_rejects_missing_column():
    df = make_split_df()
    df = df.drop(columns=["survey_year"])

    with pytest.raises(ValueError, match="survey_year"):
        split_by_year(df, [1, 2], [3])


def test_split_by_year_rejects_nan_years():
    df = make_split_df()
    df.loc[10, "survey_year"] = float("nan")

    with pytest.raises(ValueError, match="NaN"):
        split_by_year(df, [1, 2], [3])


def test_split_by_year_rejects_non_integer_column():
    df = make_split_df()
    df["survey_year"] = df["survey_year"].astype(float)

    with pytest.raises(ValueError, match="integer"):
        split_by_year(df, [1, 2], [3])


@pytest.mark.parametrize(
    "bad_year",
    [True, 1.0, "1", None],
    ids=["boolean", "float", "string", "none"],
)
def test_split_by_year_rejects_non_integer_arguments(bad_year):
    df = make_split_df()

    with pytest.raises(TypeError, match="integer"):
        split_by_year(df, [bad_year], [3])


def test_split_by_year_accepts_numpy_integers():
    df = make_split_df()
    train_years = [np.int64(1), np.int64(2)]
    test_years = [np.int64(3)]

    train_df, test_df = split_by_year(df, train_years, test_years)

    assert set(train_df["survey_year"].unique()) == {1, 2}
    assert set(test_df["survey_year"].unique()) == {3}


def test_split_by_year_rejects_empty_train_years():
    df = make_split_df()

    with pytest.raises(ValueError, match="train_years"):
        split_by_year(df, [], [3])


def test_split_by_year_rejects_empty_test_years():
    df = make_split_df()

    with pytest.raises(ValueError, match="test_years"):
        split_by_year(df, [1, 2], [])


@pytest.mark.parametrize(
    "train_years, test_years",
    [
        ([99], [3]),
        ([1, 2], [99]),
    ],
    ids=["missing_in_train", "missing_in_test"],
)
def test_split_by_year_rejects_missing_requested_year(train_years, test_years):
    df = make_split_df()

    with pytest.raises(ValueError, match="99"):
        split_by_year(df, train_years, test_years)


def test_split_by_year_rejects_overlapping_years():
    df = make_split_df()

    with pytest.raises(ValueError, match="overlap"):
        split_by_year(df, [1, 2], [2, 3])