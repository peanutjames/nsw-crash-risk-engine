import pandas as pd


# Snippet for inspecting
# python3 -c '
# from src.loader import load_data

# df = load_data("data/raw/crash_data.xlsx")
# for col in ["Urbanisation", "Road classification (admin)"]:
#     print(f"\n--- {col} ---")
#     print(df[col].value_counts(dropna=False))

CASUALTY_COLS = [
    "No. killed",
    "No. seriously injured",
    "No. moderately injured",
    "No. minor-other injured"
]

TARGET_COL = "total_casualties"

DROP_COLS = [
    TARGET_COL,
    "Degree of crash",
    "Degree of crash - detailed",
    "Crash ID",
    "is_severe",
    "Speed limit",
    "Year of crash",
    "Reporting year"
] + CASUALTY_COLS

FEATURE_COLS = [
    "Day of week of crash",
    "speed_limit_kph",
    "Urbanisation",
    "Type of location",
    "Road surface",
    "Surface condition"
    "Two-hour intervals",
    "RUM - code",
    "Key TU type",
    "Other TU type",
]

CATEGORICAL_COLS = [
    "Day of week of crash",
    "Urbanisation",
    "Type of location",
    "Road surface",
    "Surface condition"
    "Two-hour intervals",
    "RUM - code",
    "Key TU type",
    "Other TU type",
]

SPLIT_COL = "Year of crash"

# Expanded set

# FEATURE_COLS = [
#     "Month",
#     "Day of week of crash",
#     "Two-hour intervals",
#     "Street type",
#     "School zone location",
#     "Type of location",
#     "Urbanisation",
#     "Alignment",
#     "Road surface",
#     "Surface condition"
#     "Weather",
#     "Other traffic control",
#     "speed_limit_kph",
#     "RUM - code",
#     "First impact type",
#     "Key TU type",
#     "Other TU type"
# ]

# CATEGORICAL_COLS = [
#     "Month",
#     "Day of week of crash",
#     "Two-hour intervals",
#     "Street type",
#     "School zone location",
#     "Type of location",
#     "Urbanisation",
#     "Alignment",
#     "Road surface",
#     "Surface condition"
#     "Weather",
#     "Other traffic control",
#     "First impact type",
#     "Key TU type",
#     "Other TU type"
# ]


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
    cleaned = cleaned.fillna("None / Single-TU").replace({"": "None / Single-TU"})
    output["Other TU type"] = cleaned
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
    return cleaned

def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cols_to_drop = set(DROP_COLS) | {TARGET_COL}
    y = df[TARGET_COL].copy()
    X = df.drop(columns=list(cols_to_drop), errors="ignore").copy()
    return X, y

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
