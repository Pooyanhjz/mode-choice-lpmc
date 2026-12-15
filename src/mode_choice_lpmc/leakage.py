import pandas as pd


def household_overlap(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> dict[str, int | float]:
    """Report how many test households also appear in the training data.

    Overlap is reported, not raised: the caller decides what to do with it
    (for example household-grouped CV, or a note in the limitations).

    Args:
        train_df: Training DataFrame with a 'household_id' column.
        test_df: Test DataFrame with a 'household_id' column.

    Returns:
        A dict with four keys:
            n_test_households: number of distinct households in test_df.
            n_shared_households: test households that also appear in train_df.
            share_shared_households: n_shared_households / n_test_households.
            share_test_trips_from_shared: share of test_df rows (trips) that
                belong to shared households.

    Raises:
        ValueError: If either DataFrame lacks 'household_id' or has NaN in
            it, or if test_df is empty.
    """
    for name, df in [("train_df", train_df), ("test_df", test_df)]:
        if "household_id" not in df.columns:
            raise ValueError(f"{name} must contain 'household_id' column.")
        if df["household_id"].isna().any():
            raise ValueError(f"{name} contains NaN values in 'household_id' column.")
    if test_df.empty:
        raise ValueError("test_df must not be empty.")

    set_train_households = set(train_df["household_id"].unique())
    set_test_households = set(test_df["household_id"].unique())
    shared_households = set_train_households & set_test_households

    n_test_households = len(set_test_households)
    n_shared_households = len(shared_households)
    share_shared_households = n_shared_households / n_test_households

    n_test_trips_from_shared = test_df[
        test_df["household_id"].isin(shared_households)
    ].shape[0]
    n_test_trips = test_df.shape[0]
    share_test_trips_from_shared = n_test_trips_from_shared / n_test_trips

    return {
        "n_test_households": n_test_households,
        "n_shared_households": n_shared_households,
        "share_shared_households": share_shared_households,
        "share_test_trips_from_shared": share_test_trips_from_shared,
    }
