import joblib
import numpy as np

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


# PIPELINE
# SimpleImputer to fill in missing values with median
# StandardScaler to ensure coefficient weights are on the same scale
# OneHotEncoder to transform categorical types into 1s and 0s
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
