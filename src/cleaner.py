import pandas as pd

CASUALTY_COLS = [
    "No. killed",
    "No. seriously injured",
    "No. moderately injured",
    "No. minor-other injured"
]

TARGET_COL = "is_severe"

FEATURE_COLS = [
    "Day of week of crash",
    "speed_limit_kph",
    "Urbanisation",
    "Type of location",
    "Road surface",
    "Surface condition",
    "Two-hour intervals",
    "RUM - code",
    "Key TU type",
    "Other TU type",
]

NUMERIC_COLS = [
    "speed_limit_kph"
]

CATEGORICAL_COLS = [
    "Day of week of crash",
    "Urbanisation",
    "Type of location",
    "Road surface",
    "Surface condition",
    "Two-hour intervals",
    "RUM - code",
    "Key TU type",
    "Other TU type",
]

SPLIT_COL = "Year of crash"

def add_casualty_features(df: pd.DataFrame) -> pd.DataFrame:
    # We add new columns total_casualties and is_severe indicator
    output = df.copy()

    missing_cols = [col for col in CASUALTY_COLS if col not in output]
    if missing_cols:
        raise KeyError(f"Missing expected casualty columns {missing_cols}")

    output["total_casualties"] = output[CASUALTY_COLS].sum(axis=1)
    output["is_severe"] = ((output["No. killed"] > 0) | (output["No. seriously injured"] > 0)).astype(int)
    return output

def add_speed_limit_feature(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()

    if "Speed limit" not in output.columns:
        raise KeyError("Missing expected column 'Speed limit'")
    
    # Number part of str only
    extracted = output["Speed limit"].astype(str).str.extract(r"(\d+)", expand=False)
    output["speed_limit_kph"] = pd.to_numeric(extracted, errors="coerce")
    return output

def clean_urbanisation(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()

    if "Urbanisation" not in output.columns:
        raise KeyError("Missing expected column 'Urbanisation'")

    cleaned = output["Urbanisation"].astype("string").str.strip()
    cleaned = cleaned.fillna("Unknown").replace(
        {
            "": "Unknown",
            "Country unknown": "Unknown",
        }
    )
    output["Urbanisation"] = cleaned
    return output

def clean_other_tu_type(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()

    if "Other TU type" not in output.columns:
        raise KeyError("Missing expected column 'Other TU type'")

    cleaned = output["Other TU type"].astype("string").str.strip()
    cleaned = cleaned.fillna("None").replace({"": "None"})
    output["Other TU type"] = cleaned
    return output

def clean_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()

    missing_cols = [col for col in CATEGORICAL_COLS if col not in output.columns]
    if missing_cols:
        raise KeyError(f"Missing expected categorical columns {missing_cols}")

    for col in CATEGORICAL_COLS:
        output[col] = output[col].astype("string").str.strip().fillna("Unknown")
    return output

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # main clean function
    # first perform initial checks
    if df.empty:
        raise ValueError('Dataframe empty, nothing to clean')

    cleaned = add_casualty_features(df) 
    cleaned = add_speed_limit_feature(cleaned)
    cleaned = clean_urbanisation(cleaned)
    cleaned = clean_other_tu_type(cleaned)
    cleaned = clean_categoricals(cleaned)
    return cleaned

def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURE_COLS].copy(), df[TARGET_COL].copy()

def split_by_year(
    df: pd.DataFrame,
    test_year: int | None = None,
    split_col: str = SPLIT_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split df chronologically into pre-test_year train_df and test_year test_df."""

    cutoff = int(df[split_col].max()) if test_year is None else int(test_year)
    train_df = df[df[split_col] < cutoff].copy()
    test_df = df[df[split_col] == cutoff].copy()
    return train_df, test_df
