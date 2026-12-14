from collections.abc import Sequence

import numpy as np
import pandas as pd


def _validate_years(name: str, years: Sequence[int]) -> None:
    if len(years) == 0:
        raise ValueError(f"{name} must not be empty.")
    for year in years:
        if isinstance(year, bool) or not isinstance(year, (int, np.integer)):
            raise TypeError(
                f"{name} must contain only integers, got {year!r} "
                f"of type {type(year).__name__}."
            )


def split_by_year(
    df: pd.DataFrame,
    train_years: Sequence[int],
    test_years: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split an LPMC DataFrame into training and test sets by survey year.

    Args:
        df: Input LPMC DataFrame.
        train_years: Years to include in the training set.
        test_years: Years to include in the test set.

    Returns:
        A tuple containing (train_df, test_df).
        Rows belonging to unrequested years are dropped.

    Raises:
        ValueError: If survey_year is missing, contains NaN values,
            has a non-integer dtype, requested years are empty or
            missing from the DataFrame, or train and test years overlap.
        TypeError: If requested years are not integers.
    """
    if "survey_year" not in df.columns:
        raise ValueError("DataFrame must contain 'survey_year' column.")
    if df["survey_year"].isna().any():
        raise ValueError("DataFrame contains NaN values in 'survey_year' column.")
    if not pd.api.types.is_integer_dtype(df["survey_year"]):
        raise ValueError("DataFrame 'survey_year' column must be of integer dtype.")
    _validate_years("train_years", train_years)
    _validate_years("test_years", test_years)
    overlap = set(train_years) & set(test_years)
    if overlap:
        raise ValueError(
            f"train_years and test_years must not overlap, shared: {sorted(overlap)}"
        )
    available_years = set(df["survey_year"].unique())
    for name, years in [("train_years", train_years), ("test_years", test_years)]:
        missing_years = set(years) - available_years
        if missing_years:
            raise ValueError(
                f"Requested {name} missing from DataFrame: {sorted(missing_years)}"
            )
    train_df = df[df["survey_year"].isin(train_years)].copy()
    test_df = df[df["survey_year"].isin(test_years)].copy()
    return train_df, test_df
