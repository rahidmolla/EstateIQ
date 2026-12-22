"""Market Analytics page (original charts + filters + data-driven observations)."""
import streamlit as st

from src import analytics, utils

utils.setup_page("Market Analytics", "📊")
utils.page_title("Real Estate Market Analytics", "Interactive charts built from the actual Gurgaon listings.")

data = utils.load_or_stop(utils.get_analytics_data)

# ---------------------------------------------------------------- filters --
with st.sidebar:
    st.markdown("### Filters")
    sector_choice = st.multiselect("Sector", sorted(data["sector"].unique()), placeholder="All sectors")
    type_choice = st.multiselect("Property type", sorted(data["property_type"].unique()), placeholder="All types")

df = analytics.apply_filters(data, sector_choice, type_choice)
if df.empty:
    st.warning("No properties match these filters. Clear a filter to see charts.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
with c1:
    utils.kpi("Listings", f"{len(df):,}", "in current selection")
with c2:
    utils.kpi("Median price", utils.format_crore(df["price"].median()))
with c3:
    utils.kpi("Avg price / sq.ft.", f"₹ {df['price_per_sqft'].mean():,.0f}")
with c4:
    utils.kpi("Sectors", df["sector"].nunique())

with st.expander("📝 Observations from the current selection", expanded=True):
    for note in analytics.observations(df):
        st.markdown(f"- {note}")
    st.caption("Generated from the filtered data above; they update when you change the filters.")

tab_map, tab_price, tab_bhk, tab_dist, tab_words = st.tabs(
    ["🗺️ Sectors & map", "📈 Area vs price", "🛏️ BHK analysis", "📊 Distributions", "☁️ Feature word cloud"])

with tab_map:
    st.markdown("##### Sector price per sq.ft.")
    top_n = st.slider("Sectors to show in the bar chart", 5, 40, 20)
    st.plotly_chart(analytics.sector_price_per_sqft_bar(df, top_n))
    st.markdown("##### Gurgaon property location map")
    st.caption("One bubble per sector: colour = average price per sq.ft., size = average built-up area. "
               "Sectors without coordinates in the source data are not shown.")
    st.plotly_chart(analytics.sector_map(df))

with tab_price:
    available_types = sorted(df["property_type"].unique())
    chosen = st.radio("Property type", available_types, horizontal=True)
    st.plotly_chart(analytics.area_vs_price(df, chosen))
    st.plotly_chart(analytics.flat_vs_house_box(df))

with tab_bhk:
    sector_options = ["overall"] + sorted(df["sector"].unique())
    picked = st.selectbox("BHK distribution for", sector_options)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(analytics.bhk_pie(df, picked))
    with right:
        st.plotly_chart(analytics.bhk_price_box(df))
    st.plotly_chart(analytics.bhk_by_sector_bar(df))

with tab_dist:
    st.plotly_chart(analytics.price_distribution(df))

with tab_words:
    st.caption("Built from the amenity lists of all scraped listings (not affected by the filters).")
    feature_text = utils.load_or_stop(utils.get_feature_text)

    @st.cache_data(show_spinner="Drawing word cloud…")
    def cached_wordcloud(text):
        return analytics.feature_wordcloud(text, background="white")

    st.pyplot(cached_wordcloud(feature_text))
