"""Data tests: datasets exist, have the expected schema, and loaders fail gracefully."""
import pandas as pd
import pytest

from src import config
from src.feature_engineering import categorize_floor, categorize_luxury
from src.preprocessing import DataLoadError, distance_to_meters, extract_list, load_csv, parse_latlong


def test_model_dataset_schema():
    df = load_csv(config.MODEL_DATA_CSV)
    assert list(df.columns) == config.FEATURE_COLUMNS[:2] + ["price"] + config.FEATURE_COLUMNS[2:]
    assert len(df) > 3000
    assert df.isna().sum().sum() == 0, "the model dataset should have no missing values"
    assert (df["price"] > 0).all()


def test_analytics_dataset_has_coordinates_inside_gurgaon_area():
    df = load_csv(config.ANALYTICS_DATA_CSV)
    assert df[["latitude", "longitude"]].notna().all().all()
    assert df["latitude"].between(28.0, 29.0).all()
    assert df["longitude"].between(76.5, 77.5).all()


def test_missing_file_gives_readable_error(tmp_path):
    with pytest.raises(DataLoadError):
        load_csv(tmp_path / "nope.csv")


def test_corrupted_and_empty_files(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(DataLoadError):
        load_csv(empty)


def test_missing_required_column(tmp_path):
    f = tmp_path / "a.csv"
    pd.DataFrame({"x": [1]}).to_csv(f, index=False)
    with pytest.raises(DataLoadError):
        load_csv(f, required_columns=["price"])


def test_original_binning_functions():
    assert categorize_luxury(10) == "Low" and categorize_luxury(50) == "Medium"
    assert categorize_luxury(150) == "High" and categorize_luxury(500) is None
    assert categorize_floor(2) == "Low Floor" and categorize_floor(3) == "Mid Floor"
    assert categorize_floor(11) == "High Floor" and categorize_floor(-1) is None


def test_original_text_helpers():
    assert extract_list("['Gym', 'Club House']") == ["Gym", "Club House"]
    assert distance_to_meters("2.5 Km") == 2500.0
    assert distance_to_meters("99 Meter") == 99.0
    assert distance_to_meters("unknown") is None


def test_latlong_parsing_matches_source_format():
    out = parse_latlong(load_csv(config.LATLONG_CSV))
    assert out["latitude"].between(28, 29).all()
