import pandas as pd
import pytest

from src.cleaner import (
    FEATURE_COLS,
    TARGET_COL,
    CATEGORICAL_COLS,
    add_casualty_features,
    add_speed_limit_feature,
    clean_data,
    clean_urbanisation,
    clean_other_tu_type,
    clean_categoricals,
    split_xy,
    split_by_year
)


def test_add_casualty_features():
    sample = pd.DataFrame(
        {
            "No. killed": [0, 1],
            "No. seriously injured": [0, 3],
            "No. moderately injured": [2, 5],
            "No. minor-other injured": [0, 2],
        }
    )

    output = add_casualty_features(sample)
    assert output["total_casualties"].tolist() == [2, 11]
    assert output["is_severe"].tolist() == [0, 1]


def test_add_casualty_features_missing_column_raises():
    incomplete = pd.DataFrame({"No. killed": [0]})
    with pytest.raises(KeyError):
        add_casualty_features(incomplete)


def test_add_speed_limit_feature():
    sample = pd.DataFrame({"Speed limit": ["60 km/h", "40 km/h", "80kph", "Unknown"]})

    output = add_speed_limit_feature(sample)
    assert output["speed_limit_kph"].iloc[:3].tolist() == [60.0, 40.0, 80.0]
    assert pd.isna(output["speed_limit_kph"].iloc[3])


def test_add_speed_limit_feature_missing_column_raises():
    incomplete = pd.DataFrame({"Other": [1, 2]})
    with pytest.raises(KeyError):
        add_speed_limit_feature(incomplete)

def test_clean_urbanisation():
    sample = pd.DataFrame(
        {
            "Urbanisation": [
                "Sydney metro. area",
                " Country non-urban ",
                "Country unknown",
                None,
                "",
            ]
        }
    )

    output = clean_urbanisation(sample)
    assert output["Urbanisation"].tolist() == [
        "Sydney metro. area",
        "Country non-urban",
        "Unknown",
        "Unknown",
        "Unknown",
    ]


def test_clean_urbanisation_missing_column_raises():
    incomplete = pd.DataFrame({"Speed limit": ["60 km/h"]})
    with pytest.raises(KeyError):
        clean_urbanisation(incomplete)

def test_clean_other_tu_type():
    sample = pd.DataFrame(
        {
            "Other TU type": [
                "Car (sedan)",
                " Pedestrian ",
                None,
                "",
            ]
        }
    )

    output = clean_other_tu_type(sample)
    assert output["Other TU type"].tolist() == [
        "Car (sedan)",
        "Pedestrian",
        "None",
        "None",
    ]


def test_clean_other_tu_type_missing_column_raises():
    incomplete = pd.DataFrame({"Other": [1, 2]})
    with pytest.raises(KeyError):
        clean_other_tu_type(incomplete)

def test_split_by_year_and_split_xy_excludes_leakage():
    df = pd.DataFrame({col: ["x", "y", "z"] for col in FEATURE_COLS})
    df["Year of crash"] = [2023, 2024, 2025]
    df[TARGET_COL] = [0, 1, 0]
    df["total_casualties"] = [1, 3, 0]
    df["Some unexpected column"] = ["a", "b", "c"]

    train_df, test_df = split_by_year(df, test_year=2025)
    assert train_df["Year of crash"].tolist() == [2023, 2024]
    assert test_df["Year of crash"].tolist() == [2025]

    X_train, y_train = split_xy(train_df)
    assert X_train.columns.tolist() == FEATURE_COLS
    assert y_train.tolist() == [0, 1]

def test_clean_categoricals():
    sample = pd.DataFrame({col: ["a", None] for col in CATEGORICAL_COLS})
    sample["RUM - code"] = [30, 71]

    output = clean_categoricals(sample)
    assert output["RUM - code"].tolist() == ["30", "71"]
    assert output["Day of week of crash"].tolist() == ["a", "Unknown"]

def test_clean_data_end_to_end():
    raw = pd.DataFrame(
        {
            "No. killed": [0, 1],
            "No. seriously injured": [0, 0],
            "No. moderately injured": [1, 0],
            "No. minor-other injured": [0, 0],
            "Speed limit": ["60 km/h", "100 km/h"],
            "Urbanisation": [" Country non-urban ", None],
            "Other TU type": [None, "Pedestrian"],
            "Day of week of crash": ["Monday", "Tuesday"],
            "Type of location": ["T-junction", " Roundabout "],
            "Road surface": ["Sealed", "Sealed"],
            "Surface condition": ["Dry", None],
            "Two-hour intervals": ["08:00 - 09:59", "16:00 - 17:59"],
            "RUM - code": [30, 71],
            "Key TU type": ["Car (sedan/hatch)", "Motorcycle"],
        }
    )

    output = clean_data(raw)

    assert output["is_severe"].tolist() == [0, 1]
    assert output["total_casualties"].tolist() == [1, 1]
    assert output["speed_limit_kph"].tolist() == [60, 100]
    assert output["Urbanisation"].tolist() == ["Country non-urban", "Unknown"]
    assert output["Other TU type"].tolist() == ["None", "Pedestrian"]
    assert output["Type of location"].tolist() == ["T-junction", "Roundabout"]
    assert output["Surface condition"].tolist() == ["Dry", "Unknown"]
    assert output["RUM - code"].tolist() == ["30", "71"]
    assert set(FEATURE_COLS) <= set(output.columns)

def test_empty_dataframe_raises():
    with pytest.raises(ValueError):
        clean_data(pd.DataFrame())