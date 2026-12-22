"""Prediction tests: model loads, schema matches training, validation and predictions behave."""
import numpy as np
import pytest

from src import config
from src.prediction import (ModelLoadError, build_input_frame, get_form_options, load_form_data,
                            load_model_data, load_pipeline, predict_price, validate_inputs)

# Example from model-selection.ipynb cell 85 (notebook printed 3.229 Cr for this property)
NOTEBOOK_EXAMPLE = {
    "property_type": "house", "sector": "sector 102", "bedRoom": 4.0, "bathroom": 3.0, "balcony": "3+",
    "agePossession": "New Property", "built_up_area": 2750.0, "servant room": 0.0, "store room": 0.0,
    "furnishing_type": "unfurnished", "luxury_category": "Low", "floor_category": "Low Floor",
}


def test_pipeline_loads_and_schema_matches_training():
    pipeline = load_pipeline()
    assert list(pipeline.feature_names_in_) == config.FEATURE_COLUMNS
    assert list(load_form_data().columns) == config.FEATURE_COLUMNS


def test_notebook_example_is_close_to_notebook_output():
    price = predict_price(load_pipeline(), NOTEBOOK_EXAMPLE)
    # The notebook model had no random_state, so allow a tolerance around its 3.23 Cr.
    assert 2.6 < price < 3.9, price


def test_prediction_is_positive_for_every_training_row_sample():
    X = load_form_data().sample(50, random_state=0)
    predictions = np.expm1(load_pipeline().predict(X))
    assert (predictions > 0).all()


def test_input_frame_uses_training_column_order():
    assert list(build_input_frame(NOTEBOOK_EXAMPLE).columns) == config.FEATURE_COLUMNS


def test_validation_catches_bad_inputs():
    options = get_form_options(load_form_data())
    assert validate_inputs(NOTEBOOK_EXAMPLE, options) == ([], [])

    errors, _ = validate_inputs({**NOTEBOOK_EXAMPLE, "built_up_area": 0.0}, options)
    assert any("greater than 0" in e for e in errors)
    errors, _ = validate_inputs({**NOTEBOOK_EXAMPLE, "built_up_area": float("nan")}, options)
    assert errors
    errors, _ = validate_inputs({**NOTEBOOK_EXAMPLE, "sector": "sector 9999"}, options)
    assert any("sector" in e for e in errors)
    errors, _ = validate_inputs({**NOTEBOOK_EXAMPLE, "servant room": 3.0}, options)
    assert errors


def test_validation_warns_outside_training_range():
    options = get_form_options(load_form_data())
    errors, warnings = validate_inputs({**NOTEBOOK_EXAMPLE, "built_up_area": 90000.0}, options)
    assert errors == [] and warnings


def test_missing_model_file_gives_readable_error(tmp_path):
    with pytest.raises(ModelLoadError):
        load_pipeline(tmp_path / "missing.joblib")


def test_corrupted_model_file_gives_readable_error(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelLoadError):
        load_pipeline(bad)


def test_metrics_file_contains_real_numbers():
    import json
    metrics = json.loads(config.METRICS_JSON.read_text())
    assert 0.8 < metrics["cv_r2_mean_log_target"] < 1.0
    assert 0 < metrics["holdout_mae_crore"] < 2
    assert len(load_model_data()) == metrics["trained_with"]["n_rows"]
