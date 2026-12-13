import pandas as pd

MODE_LABELS = {1: "walk", 2: "cycle", 3: "public_transport", 4: "drive"}

def mode_shares(df: pd.DataFrame) -> pd.Series:
    """
    Calculate the mode shares from a LPMC DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        A DataFrame containing the LPMC data.

    Returns
    -------
    pd.Series
        A Series containing the mode shares, indexed by travel_mode.
    """
    if "travel_mode" not in df.columns:
        raise ValueError("DataFrame must contain 'travel_mode' column.")
    
    labels = df["travel_mode"].map(MODE_LABELS)
    total_trips = len(df)
    if total_trips == 0:
        return pd.Series(dtype=float)

    mode_shares = labels.value_counts(normalize=True)

    return mode_shares.reindex(MODE_LABELS.values(), fill_value=0)