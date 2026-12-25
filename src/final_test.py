from sklearn.metrics import log_loss

from src.cleaner import clean_data, split_by_year, split_xy
from src.evaluate import score
from src.loader import load_data
from src.train import build_glm, build_lgbm

# Now we test the models on the real test set and report metrics
def main():
    df = clean_data(load_data("data/raw/crash_data.xlsx"))
    df = df[df["Year of crash"] >= 2021]

    # Train on 2021-2024, test on 2025
    train, test = split_by_year(df, test_year=2025)
    X_train, y_train = split_xy(train)
    X_test, y_test = split_xy(test)

    glm, _ = score(build_glm(), X_train, y_train, X_test, y_test)
    lgbm, _ = score(build_lgbm(), X_train, y_train, X_test, y_test)
    baseline = [y_train.mean()] * len(y_test)

    print("Actual severe rate:", y_test.mean())
    print("Baseline loss:     ", log_loss(y_test, baseline))
    print("GLM: ", glm)
    print("LGBM:", lgbm)


if __name__ == "__main__":
    main()