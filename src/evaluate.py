import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss

from src.cleaner import clean_data, split_by_year, split_xy
from src.loader import load_data
from src.train import build_glm, build_lgbm

FIRST_YEAR = 2021
VALID_YEARS = [2022, 2023, 2024]  # 2025 is the final test set: not used here


def forward_chain(df):
    """Train on all earlier years, validate on one later year, repeat."""
    rows, last_predictions = [], {}
    for year in VALID_YEARS:
        train, valid = split_by_year(df, test_year=year)
        X_train, y_train = split_xy(train)
        X_valid, y_valid = split_xy(valid)

        baseline = [y_train.mean()] * len(y_valid)
        row = {"valid_year": year, "actual_rate": y_valid.mean(),
               "baseline": log_loss(y_valid, baseline)}

        for name, build in [("glm", build_glm), ("lgbm", build_lgbm)]:
            model = build()
            model.fit(X_train, y_train)
            p = model.predict_proba(X_valid)[:, 1]
            row[f"{name}_loss"] = log_loss(y_valid, p)
            row[f"{name}_mean_pred"] = p.mean()
            last_predictions[name] = (y_valid, p)
        rows.append(row)
    return pd.DataFrame(rows).set_index("valid_year"), last_predictions


def plot_calibration(predictions, path="calibration.png"):
    plt.figure(figsize=(5, 5))
    for name, (y, p) in predictions.items():
        actual, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
        plt.plot(predicted, actual, marker="o", label=name)
    plt.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    plt.xlabel("Predicted severe probability")
    plt.ylabel("Actual severe rate")
    plt.legend()
    plt.savefig(path, dpi=150, bbox_inches="tight")


def main():
    df = clean_data(load_data("data/raw/crash_data.xlsx"))
    df = df[df["Year of crash"] >= FIRST_YEAR]

    results, predictions = forward_chain(df)
    results["lgbm_gain"] = results["glm_loss"] - results["lgbm_loss"]
    print(results.round(4).T)

    plot_calibration(predictions)  # the last fold, 2024


if __name__ == "__main__":
    main()  