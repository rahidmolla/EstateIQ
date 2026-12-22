"""ML Workflow page: the 12 steps of the original capstone, with real numbers."""
import plotly.express as px
import streamlit as st

from src import utils

utils.setup_page("ML Workflow", "🧠")
utils.page_title("Machine Learning Workflow", "How raw listings became a price-prediction model.")

st.info("Everything here describes the original notebooks in `dsmp-capstone-project`. Row counts are "
        "taken from the CSV files each notebook produced; model numbers are real outputs.")

# Row counts read from the original notebook outputs (see audit report).
st.markdown("##### Data size along the pipeline")
chips = ["flats 3,017 + houses 1,044 listings", "→ merged 3,961", "→ cleaned 3,803",
         "→ outliers treated 3,555", "→ missing values imputed 3,554 (final model data)"]
utils.chips(chips)

STEPS = [
    ("1. Data collection",
     "Listings for flats and houses come from 99acres.com (`flats.csv`, `houses.csv`), and a second "
     "file describes apartment *projects* (`appartments.csv`: facilities, nearby places, price details).",
     "Everything downstream depends on this data. The two sources feed two different features: price "
     "prediction and recommendations."),
    ("2. Data preprocessing",
     "`data-preprocessing-flats`, `-houses` and `-level-2` notebooks clean text columns (prices, areas, "
     "society names), `merge-flats-and-house` joins them into one table.",
     "Raw web text cannot be modelled; it has to be turned into numbers and consistent categories first."),
    ("3. Missing value treatment",
     "`missing-value-imputation.ipynb`: built-up area is filled from super built-up area ÷ 1.105 and carpet "
     "area ÷ 0.9; missing floor number is filled with 2; the sparse `facing` column is dropped.",
     "Models cannot take empty cells. Using related columns keeps values realistic instead of using one global average."),
    ("4. Outlier treatment",
     "`outlier-treatment.ipynb`: IQR rule (Q1 − 1.5·IQR, Q3 + 1.5·IQR) on `price` and `price_per_sqft`, then "
     "manual inspection of extreme areas, BHK and bathroom counts; clear data-entry mistakes were corrected "
     "or dropped.",
     "A few absurd rows (typos, wrong units) would distort every fitted model."),
    ("5. Feature engineering",
     "`feature-engineering.ipynb`: area text → super built-up / built-up / carpet area; extra rooms → "
     "servant / store / study / pooja flags; age text → categories; `furnishDetails` → `furnishing_type`; "
     "amenity list → a weighted `luxury_score`.",
     "Turns messy descriptive columns into compact, informative numeric features."),
    ("6. Feature selection",
     "`feature-selection.ipynb` compares 8 techniques: correlation, Random Forest importance, Gradient "
     "Boosting importance, permutation importance, LASSO, RFE, linear-regression weights and SHAP. "
     "`luxury_score` and `floorNum` are binned into `luxury_category` and `floor_category`; "
     "`pooja room`, `study room` and `others` are dropped.",
     "Fewer, stronger features make a simpler model that is easier to explain and less likely to overfit."),
    ("7. Model selection",
     "`model-selection.ipynb` compares 11 algorithms (Linear, Ridge, LASSO, SVR, Decision Tree, Random Forest, "
     "Extra Trees, Gradient Boosting, AdaBoost, MLP, XGBoost) under four encodings (table below).",
     "Trying many model families on identical data shows which one fits the problem; tree ensembles win."),
    ("8. Model training",
     "Final model: `Pipeline(ColumnTransformer → RandomForestRegressor(n_estimators=500))`. "
     "Numbers → `StandardScaler`; 7 categorical columns → `OrdinalEncoder`; sector & age → `OneHotEncoder`. "
     "The target is `np.log1p(price)`. It is fitted on all rows and saved as the pipeline file.",
     "log1p makes the right-skewed price closer to normal so errors are relative, not dominated by luxury homes. "
     "One Pipeline guarantees training and prediction use identical preprocessing."),
    ("9. Cross-validation",
     "`KFold(n_splits=10, shuffle=True, random_state=42)`, scored with R² on the log target.",
     "Averaging 10 train/validation splits gives a steadier estimate than a single split."),
    ("10. Hyperparameter tuning",
     "`GridSearchCV` over n_estimators, max_depth, max_samples and max_features (128 combinations × 10 folds = "
     "1,280 fits). Best in the notebook: max_depth 20, max_features 'sqrt', max_samples 1.0, n_estimators 300, "
     "CV R² 0.902 — but that search used a *target-encoded* sector, while the exported model does not "
     "(see audit note).",
     "Searches a grid of settings with cross-validation to pick the best combination."),
    ("11. Model evaluation",
     "10-fold CV R² and an 80/20 hold-out MAE after `np.expm1` (in Crores). Numbers below were produced by "
     "this repository's training script.",
     "R² says how much variance is explained; MAE says the typical error in rupees terms."),
    ("12. Prediction",
     "The page builds a one-row DataFrame with the 12 training columns, calls `pipeline.predict`, then "
     "`np.expm1`.",
     "Reverses the log transform so the answer is in Crores."),
]
for title, what, why in STEPS:
    with st.expander(title):
        st.markdown(f"**What was done.** {what}")
        st.markdown(f"**Why.** {why}")

st.divider()
st.subheader("Evaluation of the saved model")
metrics = utils.get_metrics()
if metrics and "cv_r2_mean_log_target" in metrics:
    a, b, c, d = st.columns(4)
    a.metric("10-fold CV R² (log price)", f"{metrics['cv_r2_mean_log_target']:.3f}")
    b.metric("CV R² std", f"{metrics['cv_r2_std_log_target']:.3f}")
    c.metric("Hold-out MAE", f"{metrics['holdout_mae_crore']:.3f} Cr")
    d.metric("Hold-out R² (Crores)", f"{metrics['holdout_r2_crore']:.3f}")
    info = metrics.get("trained_with", {})
    st.caption(f"Trained on {info.get('n_rows', '?')} rows with scikit-learn {info.get('scikit_learn', '?')}; "
               f"hold-out = {metrics['holdout_n_test']} unseen rows.")
else:
    st.info("No metrics file yet. Run `python -m src.model_training`.")

st.subheader("Model selection results recorded in the notebook")
results = utils.load_or_stop(utils.get_notebook_results)
experiment = st.selectbox("Encoding experiment", results["experiment"].unique())
table = results[results["experiment"] == experiment].sort_values("mae_holdout_crore")
fig = px.bar(table, x="model", y="r2_10fold_cv", color="mae_holdout_crore", color_continuous_scale="Tealgrn_r",
             labels={"r2_10fold_cv": "10-fold CV R²", "mae_holdout_crore": "Hold-out MAE (Cr)", "model": ""},
             title=f"Algorithms compared: {experiment}")
st.plotly_chart(fig)
st.dataframe(table.drop(columns="experiment").round(4), hide_index=True)
st.caption("Copied from the outputs stored in `model-selection.ipynb` (not re-run). The notebook's LASSO result "
           "is consistent with scikit-learn's default alpha=1.0 (very strong shrinkage) being used without tuning.")

st.subheader("Original code vs added code")
st.dataframe({
    "Part": ["Cleaning, feature engineering, selection", "Preprocessor + RandomForest pipeline", "Log1p/expm1 target",
             "Recommender (TF-IDF, one-hot, scaling, cosine)", "Charts", "Pages, CSS, caching, validation"],
    "Origin": ["Original notebooks (data already cleaned)", "Original (`model-selection.ipynb`)", "Original",
               "Original (`recommender-system.ipynb`)", "Original charts, Plotly versions", "New application code"],
}, hide_index=True)
