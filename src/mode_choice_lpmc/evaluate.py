import numpy as np
import pandas as pd


def compute_metrics(
    probs: pd.DataFrame, choices: pd.Series, eps: float = 1e-15
) -> dict:
    """
    Compute evaluation metrics for a choice model's predicted probabilities.

    Parameters
    ----------
    probs : pd.DataFrame
        Predicted probabilities, one row per trip and one column per
        alternative. Column labels are the alternative codes (for example
        1 walk, 2 cycle, 3 public transport, 4 drive). Each row must sum to 1.
    choices : pd.Series
        The alternative actually chosen on each trip, using the same codes as
        the columns of ``probs``. Its index must have exactly the same labels,
        in the same order, as the index of ``probs``.
    eps : float, optional
        Lower bound applied to the probability of the chosen alternative
        before taking its log, so that a probability of 0 gives a large but
        finite log-loss instead of infinity. Default is 1e-15.

    Returns
    -------
    dict
        The computed metrics:

        - ``"accuracy"`` (float): share of trips where the alternative with the
          highest predicted probability is the one chosen.
        - ``"log_loss"`` (float): mean negative log-probability of the chosen
          alternative, ``-mean(log(max(P(chosen), eps)))``. Lower is better.
        - ``"shares_pred"`` (dict): predicted market share of each alternative,
          the mean of its probability column, keyed by alternative code.
        - ``"shares_obs"`` (dict): observed market share of each alternative,
          the fraction of trips that chose it, keyed by alternative code.
          Alternatives that no trip chose have a share of 0.

    Raises
    ------
    ValueError
        If ``probs`` or ``choices`` contain NaN values, if their indexes do
        not match, if ``choices`` contains a code that is not a column of
        ``probs``, or if any row of ``probs`` does not sum to 1.

    Notes
    -----
    The inputs are not modified.
    """
    if probs.isna().any().any():
        raise ValueError("NaN values found in predicted probabilities.")
    if choices.isna().any():
        raise ValueError("NaN values found in actual choices.")
    if not probs.index.equals(choices.index):
        raise ValueError("Index of probabilities and choices must match.")
    if not choices.isin(probs.columns).all():
        raise ValueError(
            "Choices contain values not present in the probability columns."
        )
    row_sums = probs.sum(axis=1)
    if not np.isclose(row_sums, 1, rtol=1e-6).all():
        raise ValueError("Predicted probabilities do not sum to 1 for all rows.")
    predicted_choices = probs.idxmax(axis=1)
    accuracy = (predicted_choices == choices).mean()
    rows = np.arange(len(probs))
    cols = probs.columns.get_indexer(choices)
    chosen_probs = probs.to_numpy()[rows, cols]
    log_loss = -np.mean(np.log(np.clip(chosen_probs, eps, 1)))
    shares_pred = probs.mean().to_dict()
    shares_obs = (
        choices.value_counts(normalize=True)
        .reindex(probs.columns, fill_value=0)
        .to_dict()
    )
    return {
        "accuracy": float(accuracy),
        "log_loss": float(log_loss),
        "shares_pred": shares_pred,
        "shares_obs": shares_obs,
    }
