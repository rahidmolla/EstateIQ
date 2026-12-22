"""
Data loading and preprocessing helpers.

ORIGINAL LOGIC (from recommender-system.ipynb, copied with only tiny edits):
  - extract_list, distance_to_meters, parse_price_details
NEW CODE: load_csv (friendly errors), parse_latlong (from data-visualization.ipynb),
          format_price_details (display helper).
"""
import ast
import json
import re
from pathlib import Path

import pandas as pd


class DataLoadError(Exception):
    """Raised when a dataset is missing or corrupted (shown nicely in the UI)."""


def load_csv(path, required_columns=None):
    """NEW: read a CSV and raise a readable error if it is missing/corrupted."""
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"Dataset not found: {path.name}. Expected at: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # corrupted file, bad encoding, ...
        raise DataLoadError(f"Could not read {path.name}: {exc}") from exc
    if df.empty:
        raise DataLoadError(f"{path.name} is empty.")
    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise DataLoadError(f"{path.name} is missing columns: {missing}")
    return df


# ---------------------------------------------------------------- original --
def extract_list(s):
    """"['a', 'b']" (a string) -> ['a', 'b']  (original)"""
    return re.findall(r"'(.*?)'", s)


def distance_to_meters(distance_str):
    """'2.5 Km' -> 2500.0 ; '800 Meter' -> 800.0 ; anything else -> None (original)"""
    try:
        if "Km" in distance_str or "KM" in distance_str:
            return float(distance_str.split()[0]) * 1000
        elif "Meter" in distance_str or "meter" in distance_str:
            return float(distance_str.split()[0])
        else:
            return None
    except Exception:
        return None


def parse_price_details(detail_str):
    """
    Turn the PriceDetails text of one project into flat features such as
    'area low 3 BHK', 'price high 4 BHK', 'building type_3 BHK'. (original,
    function 'refined_parse_modified_v2' in recommender-system.ipynb)
    """
    try:
        details = json.loads(detail_str.replace("'", '"'))
    except Exception:
        return {}

    extracted = {}
    for bhk, detail in details.items():
        extracted[f"building type_{bhk}"] = detail.get("building_type")

        # area: '1,605 - 2,170 sq.ft.'  or  '1,055 sq.ft.'
        area = detail.get("area", "")
        area_parts = area.split("-")
        if len(area_parts) == 1:
            try:
                value = float(area_parts[0].replace(",", "").replace(" sq.ft.", "").strip())
                extracted[f"area low {bhk}"] = value
                extracted[f"area high {bhk}"] = value
            except Exception:
                extracted[f"area low {bhk}"] = None
                extracted[f"area high {bhk}"] = None
        elif len(area_parts) == 2:
            try:
                extracted[f"area low {bhk}"] = float(area_parts[0].replace(",", "").replace(" sq.ft.", "").strip())
                extracted[f"area high {bhk}"] = float(area_parts[1].replace(",", "").replace(" sq.ft.", "").strip())
            except Exception:
                extracted[f"area low {bhk}"] = None
                extracted[f"area high {bhk}"] = None

        # price: '₹ 2.2 - 3.03 Cr'  (values in Lakh are converted to Crore)
        price_range = detail.get("price-range", "")
        price_parts = price_range.split("-")
        if len(price_parts) == 2:
            try:
                extracted[f"price low {bhk}"] = float(price_parts[0].replace("₹", "").replace(" Cr", "").replace(" L", "").strip())
                extracted[f"price high {bhk}"] = float(price_parts[1].replace("₹", "").replace(" Cr", "").replace(" L", "").strip())
                if "L" in price_parts[0]:
                    extracted[f"price low {bhk}"] /= 100
                if "L" in price_parts[1]:
                    extracted[f"price high {bhk}"] /= 100
            except Exception:
                extracted[f"price low {bhk}"] = None
                extracted[f"price high {bhk}"] = None
    return extracted


# --------------------------------------------------------------------- new --
def parse_latlong(latlong_df):
    """'28.3663° N, 76.9456° E' -> latitude / longitude floats (from data-visualization.ipynb)."""
    out = latlong_df.copy()
    out["latitude"] = out["coordinates"].str.split(",").str.get(0).str.split("°").str.get(0).astype("float")
    out["longitude"] = out["coordinates"].str.split(",").str.get(1).str.split("°").str.get(0).astype("float")
    return out


def format_price_details(detail_str):
    """NEW (display only): "{'3 BHK': {...}}" -> ['3 BHK: ₹ 2.2 - 3.03 Cr', ...] using real fields only."""
    try:
        details = ast.literal_eval(detail_str)
    except Exception:
        return []
    lines = []
    for bhk, d in details.items():
        price = d.get("price-range")
        if price:
            lines.append(f"{bhk}: {price}")
    return lines
