"""
Price prediction: load the trained pipeline, validate form input, predict.

ORIGINAL LOGIC (from the old '1_Price Predictor.py' page):
  - the 12 input columns, in this order
  - price = np.expm1(pipeline.predict(one_row_dataframe))
NEW CODE: safe loading, input validation, comparable-listing lookup.
"""
import pickle

import joblib
import numpy as np
import pandas as pd

from src import config
from src.preprocessing import load_csv


class ModelLoadError(Exception):
    """Raised when model files are missing or cannot be loaded."""


def load_pipeline(path=config.PIPELINE_FILE):
    if not path.exists():
        raise ModelLoadError(
            f"Model file '{path.name}' not found. Create it with:  python -m src.model_training")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(
            "The saved model could not be loaded (usually a scikit-learn version mismatch). "
            f"Re-create it with:  python -m src.model_training   [details: {exc}]") from exc


def load_form_data(path=config.DF_PKL):
    """df.pkl = the training feature table X; it fills the form dropdowns (original design)."""
    if not path.exists():
        raise ModelLoadError(f"'{path.name}' not found. Create it with:  python -m src.model_training")
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as exc:
        raise ModelLoadError(f"Could not read {path.name}: {exc}") from exc


def get_form_options(X):
    """Sorted unique values for every dropdown (same idea as the original page)."""
    return {
        "property_type": ["flat", "house"],
        "sector": sorted(X["sector"].unique().tolist()),
        "bedRoom": sorted(X["bedRoom"].unique().tolist()),
        "bathroom": sorted(X["bathroom"].unique().tolist()),
        "balcony": sorted(X["balcony"].unique().tolist()),
        "agePossession": sorted(X["agePossession"].unique().tolist()),
        "furnishing_type": sorted(X["furnishing_type"].unique().tolist()),
        "luxury_category": sorted(X["luxury_category"].unique().tolist()),
        "floor_category": sorted(X["floor_category"].unique().tolist()),
        "built_up_area_range": (float(X["built_up_area"].min()), float(X["built_up_area"].max())),
    }


def validate_inputs(inputs, options):
    """
    NEW. Returns (errors, warnings). Errors block prediction; warnings do not.
    The Random Forest was never trained outside the observed ranges, so values
    outside them are flagged as 'extrapolation'.
    """
    errors, warnings = [], []
    area = inputs.get("built_up_area")
    if area is None or not np.isfinite(area) or area <= 0:
        errors.append("Built-up area must be greater than 0 sq.ft.")
    else:
        low, high = options["built_up_area_range"]
        if area < low or area > high:
            warnings.append(
                f"Built-up area {area:,.0f} sq.ft. is outside the training range "
                f"({low:,.0f}-{high:,.0f}). Tree models cannot extrapolate, so treat the result with caution.")

    for column in ["property_type", "sector", "balcony", "agePossession",
                   "furnishing_type", "luxury_category", "floor_category"]:
        if inputs.get(column) not in options[column]:
            errors.append(f"'{inputs.get(column)}' is not a known value for {column}.")
    for column in ["bedRoom", "bathroom"]:
        if inputs.get(column) not in options[column]:
            errors.append(f"{column} = {inputs.get(column)} was never seen in the training data.")
    for column in ["servant room", "store room"]:
        if inputs.get(column) not in (0.0, 1.0):
            errors.append(f"{column} must be 0 (no) or 1 (yes).")
    return errors, warnings


def build_input_frame(inputs):
    """One-row DataFrame with exactly the training columns/order (same schema as training)."""
    return pd.DataFrame([[inputs[c] for c in config.FEATURE_COLUMNS]], columns=config.FEATURE_COLUMNS)


def predict_price(pipeline, inputs):
    """Estimated price in Crores:  np.expm1(pipeline.predict(...))  (original)."""
    one_df = build_input_frame(inputs)
    return float(np.expm1(pipeline.predict(one_df))[0])


def comparable_listings(model_data, sector, property_type):
    """
    NEW. Real listings from the dataset in the same sector and property type.
    Used only to put the prediction in context - it is NOT a confidence interval.
    """
    mask = (model_data["sector"] == sector) & (model_data["property_type"] == property_type)
    return model_data.loc[mask]


def load_model_data(path=config.MODEL_DATA_CSV):
    return load_csv(path, required_columns=config.FEATURE_COLUMNS + [config.TARGET_COLUMN])
