"""Price Prediction page (original model: Random Forest on log1p(price))."""
import plotly.graph_objects as go
import streamlit as st

from src import config, utils
from src.prediction import (build_input_frame, comparable_listings, get_form_options,
                            predict_price, validate_inputs)

utils.setup_page("Price Prediction", "💰")
utils.page_title("Property Price Prediction", "Estimate the price of a Gurgaon flat or house in Crores.")

pipeline = utils.load_or_stop(utils.get_pipeline)
X = utils.load_or_stop(utils.get_form_data)
model_data = utils.load_or_stop(utils.get_model_data)
metrics = utils.get_metrics()
options = get_form_options(X)

form_col, result_col = st.columns([2, 3], gap="large")

with form_col:
    st.markdown("#### Property details")
    with st.form("predict_form"):
        property_type = st.selectbox("Property type", options["property_type"])
        sector = st.selectbox("Sector", options["sector"], index=options["sector"].index("sector 102")
                              if "sector 102" in options["sector"] else 0)
        c1, c2 = st.columns(2)
        bedrooms = c1.selectbox("Bedrooms", options["bedRoom"], index=options["bedRoom"].index(3.0)
                                if 3.0 in options["bedRoom"] else 0, format_func=lambda v: str(int(v)))
        bathrooms = c2.selectbox("Bathrooms", options["bathroom"], index=options["bathroom"].index(3.0)
                                 if 3.0 in options["bathroom"] else 0, format_func=lambda v: str(int(v)))
        balcony = c1.selectbox("Balconies", options["balcony"], index=min(2, len(options["balcony"]) - 1))
        age = c2.selectbox("Property age", options["agePossession"])
        built_up_area = st.number_input("Built-up area (sq.ft.)", min_value=0.0, max_value=100000.0,
                                        value=1500.0, step=50.0)
        c3, c4 = st.columns(2)
        servant_room = c3.selectbox("Servant room", [0.0, 1.0], format_func=lambda v: "Yes" if v else "No")
        store_room = c4.selectbox("Store room", [0.0, 1.0], format_func=lambda v: "Yes" if v else "No")
        furnishing = st.selectbox("Furnishing type", options["furnishing_type"])
        c5, c6 = st.columns(2)
        luxury = c5.selectbox("Luxury category", options["luxury_category"])
        floor = c6.selectbox("Floor category", options["floor_category"])
        submitted = st.form_submit_button("Predict price", type="primary")

    if submitted:
        inputs = {
            "property_type": property_type, "sector": sector, "bedRoom": float(bedrooms),
            "bathroom": float(bathrooms), "balcony": balcony, "agePossession": age,
            "built_up_area": float(built_up_area), "servant room": float(servant_room),
            "store room": float(store_room), "furnishing_type": furnishing,
            "luxury_category": luxury, "floor_category": floor,
        }
        errors, warnings = validate_inputs(inputs, options)
        if errors:
            st.session_state.pop("prediction", None)
            for message in errors:
                st.error(message)
        else:
            try:
                price = predict_price(pipeline, inputs)
                st.session_state["prediction"] = {"inputs": inputs, "price": price, "warnings": warnings}
            except Exception as exc:       # e.g. unseen category in an old model file
                st.session_state.pop("prediction", None)
                st.error(f"Prediction failed: {exc}")

with result_col:
    result = st.session_state.get("prediction")
    if not result:
        st.markdown("#### Result")
        st.info("Fill in the property details and press **Predict price**. The estimate appears here.")
        st.caption("Tip: the model was trained on real listings, so sector, area and BHK matter most.")
    else:
        price, inputs = result["price"], result["inputs"]
        low = price - config.ORIGINAL_APP_BAND_CR
        high = price + config.ORIGINAL_APP_BAND_CR
        for message in result["warnings"]:
            st.warning(message)

        st.markdown(
            f"<div class='gre-result'><div class='label'>Estimated price</div>"
            f"<div class='price'>{utils.format_crore(price)}</div>"
            f"<div class='sub'>Legacy fixed range from the original app: {low:,.2f} – {high:,.2f} Cr "
            f"(±{config.ORIGINAL_APP_BAND_CR} Cr, <b>not</b> a statistical interval – see audit below)</div></div>",
            unsafe_allow_html=True)

        # --- visual: where the estimate sits among real listings -----------------
        comps = comparable_listings(model_data, inputs["sector"], inputs["property_type"])
        scope = f"{inputs['property_type']}s in {inputs['sector']}"
        if len(comps) < 5:
            comps = model_data[model_data["property_type"] == inputs["property_type"]]
            scope = f"all {inputs['property_type']}s (too few listings in {inputs['sector']})"
        fig = go.Figure(go.Histogram(x=comps["price"], nbinsx=30, name="Actual listings",
                                     marker_color="rgba(14,116,144,.6)"))
        fig.add_vline(x=price, line_width=3, line_color="#f97316", annotation_text="Estimate",
                      annotation_position="top")
        fig.update_layout(title=f"Estimate vs {len(comps):,} real listings: {scope}",
                          xaxis_title="Price (Cr)", yaxis_title="Listings", bargap=0.05,
                          margin=dict(t=60, b=10), height=340)
        st.plotly_chart(fig)

        st.markdown("#### Your inputs")
        st.dataframe(build_input_frame(inputs).T.rename(columns={0: "value"}).astype(str))

# ------------------------------------------------------------- below the fold --
st.divider()
m1, m2 = st.columns([2, 3], gap="large")
with m1:
    st.markdown("#### Model evaluation")
    if metrics and "cv_r2_mean_log_target" in metrics:
        a, b = st.columns(2)
        a.metric("10-fold CV R²", f"{metrics['cv_r2_mean_log_target']:.3f}",
                 f"± {metrics['cv_r2_std_log_target']:.3f}", delta_color="off")
        b.metric("Hold-out MAE", f"{metrics['holdout_mae_crore']:.2f} Cr",
                 f"{metrics['holdout_n_test']} test rows", delta_color="off")
        st.caption("R² is measured on log1p(price), as in the original notebook; MAE is in Crores after expm1. "
                   "Computed by `src/model_training.py` on this dataset.")
    else:
        st.info("No evaluation metrics found. Run `python -m src.model_training`.")

with m2:
    st.markdown("#### How the prediction works")
    st.markdown(
        "1. Your 12 inputs become a one-row table with the **same columns as training**.\n"
        "2. A `ColumnTransformer` scales numbers (`StandardScaler`), ordinal-encodes categories "
        "(`OrdinalEncoder`) and one-hot encodes sector and age (`OneHotEncoder`).\n"
        "3. A `RandomForestRegressor` (500 trees) predicts **log(1 + price)**.\n"
        "4. `np.expm1` converts that back to Crores."
    )

with st.expander("Audit of the original ±0.22 Cr price range"):
    audit = (metrics or {}).get("band_audit")
    st.markdown(
        "The original app displayed `prediction − 0.22` to `prediction + 0.22` Cr. No notebook derives this "
        "number, and it is the same width for a ₹0.3 Cr flat and a ₹20 Cr house, so it is **not a validated "
        "uncertainty estimate**. Here is how it behaves on properties the model had not seen:")
    if audit:
        st.markdown(
            f"- Only **{audit['share_of_test_rows_within_band'] * 100:.0f}%** of hold-out properties had an actual price "
            f"within ±{audit['band_crore']} Cr of the prediction.\n"
            f"- Typical (median) absolute error: **{audit['median_abs_error_crore']:.2f} Cr**; "
            f"80% of errors are below {audit['p80_abs_error_crore']:.2f} Cr; "
            f"95% below {audit['p95_abs_error_crore']:.2f} Cr.")
    else:
        st.info("Run the training script to compute this audit.")
    st.caption("These are empirical errors on one hold-out split, shown for context. They are not a guarantee "
               "for any individual property, and the main result above is a single point estimate.")
