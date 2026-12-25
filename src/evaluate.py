import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss, roc_auc_score

from src.cleaner import clean_data, split_by_year, split_xy
from src.loader import load_data
from src.train import build_glm, build_lgbm


def score(model, X_train, y_train, X_valid, y_valid):
    """Train one model, then score it on the validation year."""
    model.fit(X_train, y_train)
    p = model.predict_proba(X_valid)[:, 1]  # probability of severe
    scores = {
        "loss": log_loss(y_valid, p),
        "auc": roc_auc_score(y_valid, p),
        "mean_pred": p.mean(),
    }
    return scores, p


def plot_line(y_actual, p, name):
    actual, predicted = calibration_curve(y_actual, p, n_bins=10, strategy="quantile")
    plt.plot(predicted, actual, marker="o", label=name)


def main():
    df = clean_data(load_data("data/raw/crash_data.xlsx"))
    df = df[df["Year of crash"] >= 2021]

    rows = []
    # We use forward chaining to imitate modelling in reality: no data on future years
    for year in [2022, 2023, 2024]:  # 2025 is kept for the final test
        train, valid = split_by_year(df, test_year=year)
        X_train, y_train = split_xy(train)
        X_valid, y_valid = split_xy(valid)

        glm, glm_p = score(build_glm(), X_train, y_train, X_valid, y_valid)
        lgbm, lgbm_p = score(build_lgbm(), X_train, y_train, X_valid, y_valid)
        baseline = [y_train.mean()] * len(y_valid)

        rows.append({
            "year": year,
            "actual_rate": y_valid.mean(),
            "baseline_loss": log_loss(y_valid, baseline),
            "glm_loss": glm["loss"],
            "lgbm_loss": lgbm["loss"],
            "lgbm_gain": glm["loss"] - lgbm["loss"],
            "glm_mean_pred": glm["mean_pred"],
            "lgbm_mean_pred": lgbm["mean_pred"],
            "glm_auc": glm["auc"],
            "lgbm_auc": lgbm["auc"],
        })

    results = pd.DataFrame(rows).set_index("year")
    print(results.round(4).T)

    # The loop has finished, so y_valid, glm_p and lgbm_p are from 2024
    plt.figure(figsize=(5, 5))
    plot_line(y_valid, glm_p, "glm")
    plot_line(y_valid, lgbm_p, "lgbm")
    plt.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    plt.xlabel("Predicted severe probability")
    plt.ylabel("Actual severe rate")
    plt.legend()
    plt.savefig("calibration.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()