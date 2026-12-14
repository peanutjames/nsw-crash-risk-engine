import pandas as pd
import pytest

from src.cleaner import (
    add_casualty_features,
    add_speed_limit_feature,
    clean_data,
    clean_urbanisation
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


def test_empty_dataframe_raises():
    with pytest.raises(ValueError):
        clean_data(pd.DataFrame())