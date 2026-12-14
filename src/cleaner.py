import pandas as pd


# Snippet for inspecting
# python3 -c '
# from src.loader import load_data

# df = load_data("data/raw/crash_data.xlsx")
# for col in ["Urbanisation", "Road classification (admin)"]:
#     print(f"\n--- {col} ---")
#     print(df[col].value_counts(dropna=False))

CASUALTY_COLUMNS = [
    "No. killed",
    "No. seriously injured",
    "No. moderately injured",
    "No. minor-other injured"
]

CATEGORICAL_COLUMNS = [
    "Urbanisation",

]

def add_casualty_features(df: pd.DataFrame) -> pd.DataFrame:
    # We add new columns total_casualties and is_severe indicator
    output = df.copy()

    missing_cols = [col for col in CASUALTY_COLUMNS if col not in output]
    if missing_cols:
        raise KeyError(f"Missing expected casualty columns {missing_cols}")

    output["total_casualties"] = output[CASUALTY_COLUMNS].sum(axis=1)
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

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # main clean function
    # first perform initial checks
    if df.empty:
        raise ValueError('Dataframe empty, nothing to clean')

    cleaned = add_casualty_features(df) 
    cleaned = add_speed_limit_feature(cleaned)
    cleaned = clean_urbanisation(cleaned)
    return cleaned