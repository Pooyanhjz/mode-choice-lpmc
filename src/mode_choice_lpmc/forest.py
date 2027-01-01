import pandas as pd
from sklearn.ensemble import RandomForestClassifier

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

FORBIDDEN_COLUMNS = ["trip_id", "household_id", "person_n", "trip_n", "travel_mode"]


def fit_forest(
    train_df,
    features=BASE_FEATURES,
    n_estimators=300,
    min_samples_leaf=1,
    random_state=42,
):
    """Fit a random forest classifier for travel mode choice.

    Args:
        train_df: Training DataFrame with LPMC data, containing every column
            in features and travel_mode coded 1-4.
        features: Names of the columns used as predictors. Defaults to
            BASE_FEATURES, the same variables as the base MNL.
        n_estimators: Number of trees in the forest.
        min_samples_leaf: Minimum number of training trips in each leaf.
        random_state: Seed that makes the fitted forest reproducible.

    Returns:
        The fitted scikit-learn RandomForestClassifier.

    Raises:
        ValueError: If features contains any column in FORBIDDEN_COLUMNS.
    """
    for feat in features:
        if feat in FORBIDDEN_COLUMNS:
            raise ValueError(f"Forbidden feature {feat}")

    # Create and train the model
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(train_df[features], train_df["travel_mode"])

    return model


def predict_forest(model, test_df):
    """Compute predicted choice probabilities with a fitted random forest.

    Args:
        model: Fitted classifier returned by fit_forest.
        test_df: Test DataFrame with LPMC data, containing every column the
            model was trained on.

    Returns:
        A DataFrame of predicted probabilities, one row per trip and one column
        per alternative (1 walk, 2 cycle, 3 public transport, 4 drive). Its
        index is the same as test_df's.
    """
    features = model.feature_names_in_

    # Predict probabilities
    prob = model.predict_proba(test_df[features])

    prob_df = pd.DataFrame(prob, index=test_df.index, columns=model.classes_)
    prob_df = prob_df.reindex(columns=[1, 2, 3, 4], fill_value=0)

    return prob_df
