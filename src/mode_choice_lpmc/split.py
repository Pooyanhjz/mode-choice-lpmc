from collections.abc import Sequence

import pandas as pd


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
        NotImplementedError: Until the function is implemented.
    """
    raise NotImplementedError
