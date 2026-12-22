"""
Streamlit helpers: page setup, CSS theme, cached data loaders, small formatters.
NEW CODE (application layer only - no ML logic lives here).
"""
import html
import json

import pandas as pd
import streamlit as st

from src import config
from src.prediction import ModelLoadError, load_form_data, load_model_data, load_pipeline
from src.preprocessing import DataLoadError, load_csv
from src.recommendation import load_apartment_details, load_recommender

APP_NAME = "GURGAON REAL ESTATE INTELLIGENCE"
APP_SUBTITLE = "AI-Powered Property Analytics, Price Prediction & Recommendation Platform"

# Cards use semi-transparent greys so they look right in BOTH light and dark themes.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea { font-family: 'Inter', system-ui, sans-serif; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }
#MainMenu {visibility: hidden;} footer {visibility: hidden;}

.gre-hero { padding: 2.2rem 2.4rem; border-radius: 20px; margin-bottom: 1.4rem;
  background: linear-gradient(135deg, #0f766e 0%, #0e7490 45%, #1d4ed8 100%); color: #fff;
  box-shadow: 0 10px 30px rgba(15,118,110,.25); animation: gre-fade .6s ease-out; }
.gre-hero h1 { margin: 0 0 .35rem 0; font-size: 2.1rem; font-weight: 800; letter-spacing: .02em; color:#fff; }
.gre-hero p  { margin: 0; font-size: 1.05rem; opacity: .92; color:#fff; }
.gre-page-title h1 { margin-bottom: .1rem; font-weight: 800; }
.gre-page-title p  { opacity: .7; margin-top: 0; }

.gre-card { border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.07);
  border-radius: 16px; padding: 1.1rem 1.25rem; height: 100%; transition: transform .15s ease, box-shadow .15s ease; }
.gre-card:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(0,0,0,.10); }
.gre-card h4 { margin: 0 0 .35rem 0; font-weight: 700; }
.gre-card p, .gre-card li { opacity: .85; font-size: .93rem; margin: 0; }

.gre-kpi { border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.07);
  border-radius: 16px; padding: 1rem 1.2rem; }
.gre-kpi .label { font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; opacity: .65; }
.gre-kpi .value { font-size: 1.8rem; font-weight: 800; line-height: 1.2; }
.gre-kpi .note  { font-size: .78rem; opacity: .6; }

.gre-result { border-radius: 20px; padding: 1.6rem 1.8rem; color: #fff; margin-bottom: 1rem;
  background: linear-gradient(135deg, #0f766e, #0e7490); box-shadow: 0 10px 28px rgba(14,116,144,.3);
  animation: gre-fade .5s ease-out; }
.gre-result .label { font-size: .85rem; text-transform: uppercase; letter-spacing: .08em; opacity: .85; }
.gre-result .price { font-size: 3rem; font-weight: 800; line-height: 1.1; }
.gre-result .sub   { font-size: .85rem; opacity: .85; margin-top: .4rem; }

.gre-chip { display: inline-block; padding: .25rem .7rem; margin: .15rem .2rem .15rem 0; border-radius: 999px;
  font-size: .8rem; font-weight: 600; border: 1px solid rgba(128,128,128,.35); background: rgba(128,128,128,.1); }
.gre-prop { border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.07); border-radius: 16px;
  padding: 1rem 1.2rem; margin-bottom: .8rem; }
.gre-prop .rank { font-weight: 800; color: #0e7490; margin-right: .5rem; }
.gre-prop .score { float: right; font-weight: 700; }
.gre-prop .meta { font-size: .85rem; opacity: .75; margin-top: .25rem; }
.gre-sidebrand { font-weight: 800; letter-spacing: .04em; font-size: 1rem; line-height: 1.2; }
.gre-sidesub { font-size: .75rem; opacity: .65; }
@keyframes gre-fade { from { opacity: 0; transform: translateY(8px);} to { opacity: 1; transform: none;} }
</style>
"""


def setup_page(title, icon="🏙️"):
    """Must be the first Streamlit call on every page."""
    st.set_page_config(page_title=f"{title} · Gurgaon Real Estate Intelligence", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(f"<div class='gre-sidebrand'>🏙️ GURGAON REAL ESTATE<br>INTELLIGENCE</div>"
                    "<div class='gre-sidesub'>Property analytics · price prediction · recommendations</div>",
                    unsafe_allow_html=True)
        st.divider()


def page_title(title, subtitle=""):
    st.markdown(f"<div class='gre-page-title'><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
                unsafe_allow_html=True)


def kpi(label, value, note=""):
    st.markdown(f"<div class='gre-kpi'><div class='label'>{html.escape(label)}</div>"
                f"<div class='value'>{html.escape(str(value))}</div><div class='note'>{html.escape(note)}</div></div>",
                unsafe_allow_html=True)


def card(title, body, icon=""):
    st.markdown(f"<div class='gre-card'><h4>{icon} {html.escape(title)}</h4><p>{html.escape(body)}</p></div>",
                unsafe_allow_html=True)


def chips(items):
    st.markdown("".join(f"<span class='gre-chip'>{html.escape(str(i))}</span>" for i in items), unsafe_allow_html=True)


def format_crore(value):
    return f"₹ {value:,.2f} Cr"


def load_or_stop(func, *args):
    """Run a loader; on a known data/model error show a friendly message and stop the page."""
    try:
        return func(*args)
    except (DataLoadError, ModelLoadError) as exc:
        st.error(f"⚠️ {exc}")
        st.info("Check the README section 'Model training' to regenerate the missing files.")
        st.stop()


# -------------------------------------------------------------- cached loaders --
@st.cache_resource(show_spinner="Loading model…")
def get_pipeline():
    return load_pipeline()


@st.cache_data(show_spinner=False)
def get_form_data():
    return load_form_data()


@st.cache_data(show_spinner=False)
def get_model_data():
    return load_model_data()


@st.cache_data(show_spinner=False)
def get_analytics_data():
    from src.analytics import REQUIRED_COLUMNS
    return load_csv(config.ANALYTICS_DATA_CSV, required_columns=REQUIRED_COLUMNS)


@st.cache_data(show_spinner=False)
def get_feature_text():
    if not config.FEATURE_TEXT_TXT.exists():
        raise DataLoadError(f"{config.FEATURE_TEXT_TXT.name} not found in datasets/.")
    return config.FEATURE_TEXT_TXT.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def get_metrics():
    """Real metrics written by model_training.py (None if the model was never trained)."""
    if not config.METRICS_JSON.exists():
        return None
    try:
        return json.loads(config.METRICS_JSON.read_text())
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_notebook_results():
    return load_csv(config.NOTEBOOK_RESULTS_CSV)


@st.cache_resource(show_spinner="Loading recommender…")
def get_recommender():
    return load_recommender()


@st.cache_data(show_spinner=False)
def get_apartment_details():
    return load_apartment_details()


def load_profile():
    """Read config/profile.json (all fields empty until the owner fills them in)."""
    try:
        return json.loads(config.PROFILE_JSON.read_text(encoding="utf-8"))
    except Exception:
        return {}


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")
