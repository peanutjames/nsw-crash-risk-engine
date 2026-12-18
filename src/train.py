import joblib
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from src.cleaner import CATEGORICAL_COLS, NUMERIC_COLS, clean_data, split_by_year, split_xy
from src.loader import load_data

FIRST_YEAR = 2021

def build_glm():
    num_pipeline = Pipeline(steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    cat_pipeline = OneHotEncoder(handle_unknown="ignore", min_frequency=50)

    preprocessor = ColumnTransformer(transformers = [
        ('num_pipeline', num_pipeline, NUMERIC_COLS),
        ('cat_pipeline', cat_pipeline, CATEGORICAL_COLS)
    ])

    return make_pipeline(
        preprocessor,
        LogisticRegression(max_iter=1000)
    )


def main():
    # Basic cleaning
    df = clean_data(load_data("data/raw/crash_data.xlsx"))
    df = df[df["Year of crash"] >= FIRST_YEAR]

    train_full, _test = split_by_year(df)
    train, valid = split_by_year(train_full)

    X_train, y_train = split_xy(train)
    X_valid, y_valid = split_xy(valid)

    glm = build_glm()
    glm.fit(X_train, y_train)

    predicted = glm.predict_proba(X_valid)[:, 1]
    # Baseline predicts the constant training positive rate for every validation row
    baseline = [y_train.mean()] * len(y_valid)
    print("Baseline log loss:", log_loss(y_valid, baseline))
    print("GLM log loss:     ", log_loss(y_valid, predicted))

    Path("models").mkdir(exist_ok=True)
    joblib.dump(glm, "models/glm.joblib")


if __name__ == "__main__":
    main()