"""
Central configuration: file paths, column lists and recommender weights.

NEW CODE (not from the notebooks). Everything uses paths relative to the
project root so the app runs on Windows, macOS, Linux and Streamlit Cloud.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"
MODELS_DIR = ROOT / "models"
CONFIG_DIR = ROOT / "config"
ASSETS_DIR = ROOT / "assets"
PRIVATE_DIR = ROOT / "private"          # git-ignored; local-only resume copy

# ---- datasets (all copied unchanged from the original repositories) ----
MODEL_DATA_CSV = DATASETS_DIR / "gurgaon_properties_post_feature_selection_v2.csv"
ANALYTICS_DATA_CSV = DATASETS_DIR / "data_viz1.csv"
APARTMENTS_CSV = DATASETS_DIR / "appartments.csv"       # original spelling kept
LATLONG_CSV = DATASETS_DIR / "latlong.csv"
NOTEBOOK_RESULTS_CSV = DATASETS_DIR / "notebook_model_comparison.csv"
FEATURE_TEXT_TXT = DATASETS_DIR / "feature_text.txt"

# ---- generated artifacts (created by the training scripts) ----
# joblib + zlib compression: 146 MB as raw pickle -> ~35 MB (GitHub limit is 100 MB)
PIPELINE_FILE = MODELS_DIR / "pipeline.joblib"
DF_PKL = MODELS_DIR / "df.pkl"
METRICS_JSON = MODELS_DIR / "metrics.json"
RECOMMENDER_NPZ = MODELS_DIR / "recommender.npz"

PROFILE_JSON = CONFIG_DIR / "profile.json"

# ---- model feature schema (taken from model-selection.ipynb) ----
# This exact order is used for training AND prediction.
FEATURE_COLUMNS = [
    "property_type", "sector", "bedRoom", "bathroom", "balcony",
    "agePossession", "built_up_area", "servant room", "store room",
    "furnishing_type", "luxury_category", "floor_category",
]
TARGET_COLUMN = "price"

NUMERIC_COLUMNS = ["bedRoom", "bathroom", "built_up_area", "servant room", "store room"]
ORDINAL_COLUMNS = ["property_type", "sector", "balcony", "agePossession",
                   "furnishing_type", "luxury_category", "floor_category"]
ONE_HOT_COLUMNS = ["sector", "agePossession"]

# ---- recommender weights ----
# The notebook (recommender-system.ipynb, last definition) and the deployed
# Streamlit page use DIFFERENT weights for
#   weight1 * facilities(TF-IDF) + weight2 * structured(OHE) + weight3 * location
# Both are kept here so the difference is visible. See README / audit report.
RECOMMENDER_WEIGHTS = {
    "Deployed app (0.5 / 0.8 / 1)": (0.5, 0.8, 1.0),
    "Notebook (30 / 20 / 8)": (30.0, 20.0, 8.0),
}
DEFAULT_WEIGHTS_NAME = "Deployed app (0.5 / 0.8 / 1)"

# The original app's fixed +/- band around the prediction (in Crores).
ORIGINAL_APP_BAND_CR = 0.22
