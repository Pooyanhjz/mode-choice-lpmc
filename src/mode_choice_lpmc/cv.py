def household_folds(df, n_splits=5, random_state=42):
    """Split trips into cross-validation folds without splitting households.

    All trips of a household fall in the same fold, so no household appears in
    both the training and the validation part of a pair.

    Args:
        df: DataFrame with LPMC data, one row per trip, containing
            household_id.
        n_splits: Number of folds.
        random_state: Seed that makes the folds reproducible.

    Returns:
        A list of n_splits pairs (train_pos, val_pos). Both hold row positions,
        not index labels, so use them with df.iloc[...].

    Raises:
        ValueError: If household_id is missing from df.
    """
    raise NotImplementedError("This function is not completely implemented yet!")
