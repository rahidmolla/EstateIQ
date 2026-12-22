"""Home / Overview page. Every number on this page is computed from the datasets."""
import streamlit as st

from src import utils

utils.setup_page("Home", "🏙️")

st.markdown(f"<div class='gre-hero'><h1>{utils.APP_NAME}</h1><p>{utils.APP_SUBTITLE}</p></div>",
            unsafe_allow_html=True)

model_data = utils.load_or_stop(utils.get_model_data)
analytics_data = utils.load_or_stop(utils.get_analytics_data)

# ---- KPIs from the actual data ----
c1, c2, c3, c4 = st.columns(4)
with c1:
    utils.kpi("Properties in dataset", f"{len(model_data):,}", "model-ready dataset")
with c2:
    utils.kpi("Sectors / localities", model_data["sector"].nunique(), "distinct values")
with c3:
    utils.kpi("Median price", utils.format_crore(model_data["price"].median()), "all property types")
with c4:
    share_flats = (model_data["property_type"] == "flat").mean() * 100
    utils.kpi("Flats vs houses", f"{share_flats:.0f}% / {100 - share_flats:.0f}%", "share of listings")

st.write("")
st.subheader("What this application does")
st.write(
    "This project turns a data-science capstone (scraped Gurgaon listings → cleaning → feature engineering → "
    "model selection) into one interactive app. You can **predict a property price**, **explore the market**, "
    "**find similar apartment projects**, inspect the **dataset**, and read how the **ML workflow** was built."
)

st.subheader("Modules")
modules = [
    ("pages/1_Price_Prediction.py", "💰", "Price Prediction",
     "Random Forest model trained on 12 property features. Enter details, get an estimate in Crores."),
    ("pages/2_Market_Analytics.py", "📊", "Market Analytics",
     "Interactive sector map, price-per-sq.ft., BHK mix, flat vs house and a feature word cloud."),
    ("pages/3_Property_Recommendation.py", "🏘️", "Property Recommendation",
     "Top-5 similar projects from facilities (TF-IDF), structure and location (cosine similarity)."),
    ("pages/4_Dataset_Explorer.py", "🗂️", "Dataset Explorer",
     "Preview, missing values, duplicates, statistics, correlations and CSV download."),
    ("pages/5_ML_Workflow.py", "🧠", "ML Workflow",
     "From raw data to the saved model: every step, with the real evaluation numbers."),
    ("pages/6_Resume_Portfolio.py", "👤", "Resume & Portfolio",
     "About the builder, skills, projects and an optional resume upload."),
]
cols = st.columns(3)
for i, (path, icon, title, desc) in enumerate(modules):
    with cols[i % 3]:
        utils.card(title, desc, icon)
        st.page_link(path, label=f"Open {title}", icon=icon)
        st.write("")

st.subheader("Dataset overview")
left, right = st.columns([3, 2])
with left:
    overview = {
        "Dataset": ["Model-ready (price prediction)", "Analytics (map & charts)", "Apartment projects (recommender)"],
        "Rows": [len(model_data), len(analytics_data), len(utils.load_or_stop(utils.get_apartment_details))],
        "Used for": ["Training the price model", "Market Analytics page", "Recommendation page"],
    }
    st.dataframe(overview, hide_index=True)
with right:
    missing_sectors = sorted(set(model_data["sector"]) - set(analytics_data["sector"]))
    st.caption(
        f"The analytics dataset has {len(model_data) - len(analytics_data):,} fewer rows because sectors without "
        f"coordinates ({', '.join(missing_sectors)}) are not on the map data."
    )

st.subheader("Key technologies")
utils.chips(["Python", "Streamlit", "Pandas", "NumPy", "Scikit-learn", "Random Forest", "ColumnTransformer",
             "Pipeline", "K-Fold CV", "TF-IDF", "Cosine similarity", "Plotly", "Matplotlib", "WordCloud"])
