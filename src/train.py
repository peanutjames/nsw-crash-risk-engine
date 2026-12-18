import joblib
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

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

def build_lgbm():
    preprocessor = ColumnTransformer(transformers = [
        ('cat_pipeline', OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL_COLS),
        ("num_pipeline", "passthrough", NUMERIC_COLS)
    ])

    return make_pipeline(
        preprocessor,
        LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=50,
            random_state=0,
            verbose=-1,
        )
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

    lgbm = build_lgbm()
    lgbm.fit(X_train, y_train)

    glm_predicted = glm.predict_proba(X_valid)[:, 1]
    lgbm_predicted = lgbm.predict_proba(X_valid)[:, 1]
    # Baseline predicts the constant training positive rate for every validation row
    baseline = [y_train.mean()] * len(y_valid)
    print("Baseline log loss:", log_loss(y_valid, baseline))
    print("GLM log loss:     ", log_loss(y_valid, glm_predicted))
    print("LGBM log loss:     ", log_loss(y_valid, lgbm_predicted))

    Path("models").mkdir(exist_ok=True)
    joblib.dump(glm, "models/glm.joblib")
    joblib.dump(lgbm, "models/lgbm.joblib")

if __name__ == "__main__":
    main()