from pathlib import Path

import joblib

from src.cleaner import clean_data, split_xy
from src.loader import load_data
from src.train import build_glm, build_lgbm


def main():
    df = clean_data(load_data("data/raw/crash_data.xlsx"))
    df = df[df["Year of crash"].between(2021, 2024)]  # same years as the 2025 test
    X, y = split_xy(df)

    saved = {
        "glm": build_glm().fit(X, y),
        "lgbm": build_lgbm().fit(X, y),
        "data": X,  # used for the app's dropdowns and crash counts
    }
    Path("models").mkdir(exist_ok=True)
    joblib.dump(saved, "models/models.joblib")


if __name__ == "__main__":
    main()