from mode_choice_lpmc.data import load_lpmc
from mode_choice_lpmc.evaluate import compute_metrics
from mode_choice_lpmc.mnl import estimate_mnl, predict_probabilities
from mode_choice_lpmc.split import split_by_year


def main():
    df = load_lpmc()
    train_df, test_df = split_by_year(df, train_years=[1, 2], test_years=[3])

    results = estimate_mnl(train_df, "mnl_v1_1")
    betas = results.get_beta_values()

    probs = predict_probabilities(test_df, betas)
    choices = test_df["travel_mode"]

    metrics = compute_metrics(probs, choices)
    print("Accuracy:", metrics["accuracy"])
    print("Log-loss:", metrics["log_loss"])
    print("Predicted shares:", metrics["shares_pred"])
    print("Observed shares:", metrics["shares_obs"])


if __name__ == "__main__":
    main()
