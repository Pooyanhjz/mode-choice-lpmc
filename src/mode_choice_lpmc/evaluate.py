import pandas as pd


def compute_metrics(
    probs: pd.DataFrame, choices: pd.Series, eps: float = 1e-15
) -> dict:
    """
    Compute evaluation metrics for a multinomial logit model.

    Parameters
    ----------
    probs : pd.DataFrame
        A DataFrame containing predicted probabilities for each alternative.
    choices : pd.Series
        A Series containing the actual choices made by individuals.
    eps : float, optional
        A small value to avoid log(0) in log-likelihood calculation. Default is 1e-15.

    Returns
    -------
    dict[str, float]
        A dictionary containing the computed metrics:
            - 'Accuracy': The proportion of correct predictions.
            - 'Log-loss': The negative log-likelihood of the predicted probabilities.
            - 'Predicted shares': A dictionary with the predicted share for each alternative.
            - 'Observed shares': A dictionary with the observed share for each alternative.
    """
    raise NotImplementedError(
        "This function is a placeholder and needs to be implemented."
    )
