"""Dataset Explorer: preview, schema, missing values, duplicates, statistics, correlation, download."""
import pandas as pd
import plotly.express as px
import streamlit as st

from src import utils

utils.setup_page("Dataset Explorer", "🗂️")
utils.page_title("Dataset Explorer", "Inspect the cleaned data behind the model and the charts.")

DATASETS = {
    "Model-ready dataset (used to train the price model)": utils.get_model_data,
    "Analytics dataset (used by Market Analytics, includes coordinates)": utils.get_analytics_data,
}
choice = st.selectbox("Dataset", list(DATASETS))
full = utils.load_or_stop(DATASETS[choice])

# optional filters (only for columns that exist)
with st.sidebar:
    st.markdown("### Filters")
    sectors = st.multiselect("Sector", sorted(full["sector"].unique()), placeholder="All sectors") \
        if "sector" in full else []
    types = st.multiselect("Property type", sorted(full["property_type"].unique()), placeholder="All types") \
        if "property_type" in full else []
df = full
if sectors:
    df = df[df["sector"].isin(sectors)]
if types:
    df = df[df["property_type"].isin(types)]

c1, c2, c3, c4 = st.columns(4)
with c1:
    utils.kpi("Rows", f"{len(df):,}", f"of {len(full):,} total")
with c2:
    utils.kpi("Columns", df.shape[1])
with c3:
    utils.kpi("Missing cells", f"{int(df.isna().sum().sum()):,}")
with c4:
    utils.kpi("Duplicate rows", f"{int(df.duplicated().sum()):,}")

if df.empty:
    st.warning("No rows match the filters.")
    st.stop()

tabs = st.tabs(["Preview", "Schema", "Missing values", "Duplicates", "Statistics",
                "Categorical", "Correlation", "Download"])

with tabs[0]:
    rows = st.slider("Rows to preview", 5, min(200, len(df)), min(25, len(df))) if len(df) > 5 else len(df)
    st.dataframe(df.head(rows))

with tabs[1]:
    schema = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values,
                           "non-null": df.notna().sum().values, "unique values": df.nunique().values})
    st.dataframe(schema, hide_index=True)

with tabs[2]:
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        st.success("No missing values in this selection.")
    else:
        table = pd.DataFrame({"column": missing.index, "missing": missing.values,
                              "percent": (missing.values / len(df) * 100).round(2)})
        st.dataframe(table, hide_index=True)
        st.plotly_chart(px.bar(table, x="column", y="percent", title="Missing values (%)"))

with tabs[3]:
    dup_mask = df.duplicated(keep=False)
    st.write(f"**{int(df.duplicated().sum()):,}** duplicate rows (second and later copies).")
    if dup_mask.any():
        st.caption("All rows that have at least one identical copy:")
        st.dataframe(df[dup_mask].sort_values(list(df.columns)).head(200))
        st.caption("Duplicates are kept in the model data, as in the original notebooks.")

with tabs[4]:
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        st.info("No numeric columns.")
    else:
        st.dataframe(numeric.describe().T.round(3))

with tabs[5]:
    categorical = df.select_dtypes(exclude="number").columns.tolist()
    if not categorical:
        st.info("No categorical columns.")
    else:
        column = st.selectbox("Column", categorical)
        counts = df[column].value_counts().head(30).reset_index()
        counts.columns = [column, "count"]
        st.plotly_chart(px.bar(counts, x=column, y="count", title=f"{column}: top {len(counts)} values"))

with tabs[6]:
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        st.info("Need at least two numeric columns.")
    else:
        corr = numeric.corr().round(2)
        st.plotly_chart(px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
                                  zmin=-1, zmax=1, title="Correlation heatmap (numeric columns)"))

with tabs[7]:
    st.write(f"Download the {len(df):,} rows currently selected.")
    st.download_button("Download filtered data as CSV", utils.to_csv_bytes(df),
                       file_name="gurgaon_filtered_data.csv", mime="text/csv", type="primary")
