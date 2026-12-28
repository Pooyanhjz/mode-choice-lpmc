BASE_FEATURES = [
    "dur_walking",
    "dur_cycling",
    "dur_driving",
    "dur_pt_access",
    "dur_pt_rail",
    "dur_pt_bus",
    "dur_pt_int",
    "cost_transit",
    "cost_driving_fuel",
    "cost_driving_ccharge",
]


def fit_forest(
    train_df, features, n_estimators=300, min_samples_leaf=1, random_state=42
):
    """Fit a random forest classifier for travel mode choice.

    Args:
        train_df: Training DataFrame with LPMC data, containing every column
            in features and travel_mode coded 1-4.
        features: Names of the columns used as predictors. Defaults to
            BASE_FEATURES, the same variables as the base MNL.
        random_state: Seed that makes the fitted forest reproducible.

    Returns:
        The fitted scikit-learn RandomForestClassifier.
    """
    raise NotImplementedError("fit_forest is not implemented yet.")


def predict_forest(model, test_df):
    """Compute predicted choice probabilities with a fitted random forest.

    Args:
        model: Fitted classifier returned by fit_forest.
        test_df: Test DataFrame with LPMC data, containing every column in
            features.
        features: Names of the columns used as predictors, the same and in
            the same order as in fit_forest. Defaults to BASE_FEATURES.

    Returns:
        A DataFrame of predicted probabilities, one row per trip and one column
        per alternative (1 walk, 2 cycle, 3 public transport, 4 drive). Its
        index is the same as test_df's.
    """
    raise NotImplementedError("pred_forest is not implemented yet.")
