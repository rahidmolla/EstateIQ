"""Property Recommendation page (original TF-IDF + cosine-similarity recommender)."""
import html

import pandas as pd
import streamlit as st

from src import config, utils
from src.preprocessing import format_price_details
from src.recommendation import properties_near_location, recommend_properties_with_scores

utils.setup_page("Property Recommendation", "🏘️")
utils.page_title("Property Recommendation", "Find apartment projects similar to one you like.")

rec = utils.load_or_stop(utils.get_recommender)
details = utils.load_or_stop(utils.get_apartment_details)

tab_similar, tab_nearby = st.tabs(["🏘️ Similar properties", "📍 Nearby locations"])

# ------------------------------------------------------------ similar --
with tab_similar:
    left, right = st.columns([3, 2])
    with left:
        selected = st.selectbox("Select an apartment project", sorted(rec.names))
    with right:
        top_n = st.slider("Number of recommendations", 3, 10, 5)

    with st.expander("Advanced: similarity weights"):
        st.markdown(
            "The score is `w1 × facilities + w2 × structure + w3 × location`. The original **notebook** and the "
            "original **deployed app** used different weights, so both are available. Which one is "
            "authoritative is still an open decision.")
        weight_name = st.radio("Weights", list(config.RECOMMENDER_WEIGHTS),
                               index=list(config.RECOMMENDER_WEIGHTS).index(config.DEFAULT_WEIGHTS_NAME))
    weights = config.RECOMMENDER_WEIGHTS[weight_name]

    if st.button("Recommend", type="primary"):
        st.session_state["rec_query"] = (selected, top_n, weight_name)

    query = st.session_state.get("rec_query")
    if query:
        name, n, wname = query
        try:
            result = recommend_properties_with_scores(rec, name, n, config.RECOMMENDER_WEIGHTS[wname])
        except KeyError as exc:
            st.error(str(exc))
            st.stop()

        st.markdown(f"##### Top {n} properties similar to **{html.escape(name)}**")
        max_score = sum(config.RECOMMENDER_WEIGHTS[wname])
        for rank, row in enumerate(result.itertuples(index=False), start=1):
            info = details.loc[row.PropertyName] if row.PropertyName in details.index else None
            sub = html.escape(str(info["PropertySubName"])) if info is not None else ""
            prices = " · ".join(format_price_details(info["PriceDetails"])) if info is not None else ""
            link = str(info["Link"]) if info is not None and str(info["Link"]).startswith("http") else ""
            link_html = f" · <a href='{html.escape(link)}' target='_blank'>source listing</a>" if link else ""
            st.markdown(
                f"<div class='gre-prop'><span class='score'>score {row.SimilarityScore:.2f} "
                f"({row.SimilarityScore / max_score * 100:.0f}% of max)</span>"
                f"<span class='rank'>#{rank}</span><b>{html.escape(row.PropertyName)}</b>"
                f"<div class='meta'>{sub}</div><div class='meta'>{html.escape(prices)}{link_html}</div>"
                f"<div class='meta'>Facilities {row.FacilitiesSim:.2f} · Structure {row.StructureSim:.2f} · "
                f"Location {row.LocationSim:.2f} <i>(cosine similarity, −1 to 1)</i></div></div>",
                unsafe_allow_html=True)

        st.markdown("##### Compare")
        compare = pd.DataFrame({
            "Property": [name] + result["PropertyName"].tolist(),
            "Weighted score": [None] + result["SimilarityScore"].round(3).tolist(),
            "Facilities sim.": [None] + result["FacilitiesSim"].round(3).tolist(),
            "Structure sim.": [None] + result["StructureSim"].round(3).tolist(),
            "Location sim.": [None] + result["LocationSim"].round(3).tolist(),
        })
        compare["Description"] = [details.loc[p, "PropertySubName"] if p in details.index else "" for p in compare["Property"]]
        compare["Price ranges"] = [" · ".join(format_price_details(details.loc[p, "PriceDetails"]))
                                   if p in details.index else "" for p in compare["Property"]]
        st.dataframe(compare, hide_index=True)
        st.caption("First row is the property you selected. Only fields present in the source data are shown; "
                   "no images, addresses or amenities are invented.")
    else:
        st.info("Pick a project and press **Recommend**.")

# ------------------------------------------------------------- nearby --
with tab_nearby:
    st.markdown("Find projects within a distance of a landmark (metro station, school, mall, …).")
    a, b = st.columns([3, 2])
    with a:
        location = st.selectbox("Location", sorted(rec.location_names))
    with b:
        radius = st.number_input("Radius (km)", min_value=0.1, max_value=50.0, value=3.0, step=0.5)

    if st.button("Search nearby", type="primary"):
        st.session_state["near_query"] = (location, radius)

    near = st.session_state.get("near_query")
    if near:
        found = properties_near_location(rec, *near)
        if found.empty:
            st.warning(f"No projects within {near[1]:g} km of '{near[0]}'. Try a larger radius.")
        else:
            st.success(f"{len(found)} project(s) within {near[1]:g} km of {near[0]}")
            st.dataframe(found.rename(columns={"PropertyName": "Property", "DistanceKm": "Distance (km)"}),
                         hide_index=True)
        st.caption("Distances come from the listing pages. A property with no recorded distance to a place is "
                   "treated as 54 km away (the original notebook's placeholder) and never appears below 50 km.")
