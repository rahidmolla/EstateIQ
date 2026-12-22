# Audit report (Phase 1 & 2)

Both ZIP files were fully inspected: every Python file, all 16 notebooks (code + stored outputs), all CSVs and
all pickles. Nothing in the original notebooks was re-run except the recommender and the final model
(to verify and regenerate the artifacts).

## 1. Inventory

### `dsmp-capstone-project-master` (data-science notebooks)
| Stage | Notebook | Output |
|---|---|---|
| Collect + clean flats / houses | `data-preprocessing-flats`, `-houses`, `-level-2`, `merge-flats-and-house` | `flats.csv` (3,017 rows), `houses.csv` (1,044) → `gurgaon_properties.csv` (3,961) → `gurgaon_properties_cleaned_v2.csv` (3,803) |
| Outliers | `outlier-treatment` | `…_outlier_treated.csv` (3,555) |
| Missing values | `missing-value-imputation` | `…_missing_value_imputation.csv` (3,554) |
| Feature engineering | `feature-engineering` | `luxury_score`, furnishing, rooms, area columns |
| Feature selection | `feature-selection`, `feature-selection-and-feature-engineering` | `…_post_feature_selection.csv` (label-encoded) |
| Model selection + export | `model-selection` | `pipeline.pkl`, `df.pkl` (**not in the ZIP**) |
| Recommender | `recommender-system` | `cosine_sim1/2/3`, location distances |
| Charts | `data-visualization` | `data_viz1.csv`, `feature_text.pkl` |
| EDA / other | `eda-univariate`, `eda-multivariate`, `eda-pandas-profiling`, `insights-module`, `output_report.html`, `baseline` | analysis only |

### `real-estate-app-master` (Streamlit app)
`Home.py` (default Streamlit template text), three pages (Price Predictor, Analysis App, Recommend Apartments),
`latlong_scraper.py`, and `datasets/` with `cosine_sim1-3.pkl`, `location_distance.pkl`, `feature_text.pkl`, `data_viz1.csv`.

## 2. Notebook → application map
| Original | Where it lives now |
|---|---|
| `model-selection` (final pipeline, log1p/expm1, KFold, split, MAE) | `src/model_training.py`, `src/prediction.py`, page 1, page 5 |
| `feature-selection` (`categorize_luxury`, `categorize_floor`) | `src/feature_engineering.py` (copied unchanged) |
| `recommender-system` (TF-IDF, parsing, OHE, scaling, cosine) | `src/recommendation.py`, `src/preprocessing.py`, page 3 |
| `data-visualization` + old *Analysis App* page | `src/analytics.py`, page 2 |
| old *Price Predictor* page | page 1 + `src/prediction.py` |
| cleaning / imputation / outlier / feature-engineering notebooks | **Not re-run.** Their output CSVs are used; steps are documented on page 5 |
| `eda-*`, `insights-module`, `output_report.html`, `baseline` | Not ported (Dataset Explorer covers the basic EDA) |
| `latlong_scraper.py` | Not used (see finding 10). `latlong.csv` is used instead |

## 3. Reused directly vs. new
Copied from the notebooks with no logic change: `categorize_luxury`, `categorize_floor`, furnishing map,
`extract_list`, `distance_to_meters`, `parse_price_details` (was `refined_parse_modified_v2`), the
ColumnTransformer/Pipeline, the KFold + hold-out evaluation, the three similarity builders, the recommend
function (same weighted sum), the original chart definitions. Every function's docstring says "original" or "new".

## 4. Findings

| # | Finding | What I did |
|---|---|---|
| 1 | `pipeline.pkl` and `df.pkl` are git-ignored and **missing** from the app ZIP | Re-created by `python -m src.model_training` from the notebook's final cells |
| 2 | `location_distance.pkl` **cannot be loaded** with current pandas (BlockPlacement error) | Rebuilt from `appartments.csv`; artifacts now stored as `.npz` (no pandas pickles) |
| 3 | The three `cosine_sim*.pkl` files ARE valid | Rebuilt matrices equal them (max diff ≈ 1e-15) — covered by a test |
| 4 | **Recommender weights conflict**: notebook final cell `30·sim1 + 20·sim2 + 8·sim3`; deployed app `0.5·sim1 + 0.8·sim2 + 1·sim3`; a scratch cell has `6/5/3` | Both implemented and selectable; default = deployed app. On average only 3.6 of the top 5 results agree; only 38 of 246 properties get an identical list. **Decision needed (see §5)** |
| 5 | The exported model is a plain `RandomForestRegressor(n_estimators=500)`. The GridSearchCV result (`max_depth=20, max_features='sqrt', n_estimators=300`, CV R² 0.902) was run on a *different* preprocessor (target-encoded sector) and was **never applied** | Exported model reproduced as-is. Optional `--tune` flag added. **Decision needed** |
| 6 | The exported preprocessor (ordinal + one-hot on sector & age only) is not exactly any of the four encodings compared in the notebook | Documented on page 5; real metrics computed for the exported pipeline |
| 7 | The ±0.22 Cr band in the old app has no derivation in any notebook and is a constant width | Audited on hold-out data: only 57% of actual prices fall within ±0.22 Cr (median error 0.17, 80th pct 0.62, 95th pct 1.96 Cr). The app shows the point estimate, the legacy band labelled "not a statistical interval", and this audit |
| 8 | `data_viz1.csv` has 3,329 rows vs 3,554: sectors `dwarka expressway`, `sector 70a`, `sohna road` have no coordinates, dropping 225 listings from the analytics data | Kept the original file; the Home page states the difference. No coordinates were invented |
| 9 | `gurgaon_properties_post_feature_selection_v2.csv` (used by the model) is the label-decoded twin of the notebook's export; **no notebook creates it**. Numeric columns are identical | Used as-is |
| 10 | `latlong_scraper.py` scrapes Google with a CSS class that no longer exists and uses `DataFrame.append` (removed in pandas 2) | Not used |
| 11 | Old app bugs: `groupby().mean()` over text columns (fails on pandas ≥ 2), `st.pyplot()` with no figure, deprecated `seaborn.distplot` and `scatter_mapbox`, a stray recommender call at import, built-up area could be 0, radius results rounded to whole km (<500 m showed "0 kms") | Fixed in the new code |
| 12 | Raw `pipeline.pkl` would be **146 MB** (GitHub limit 100 MB) | Saved with joblib + zlib → **35 MB**, identical model |
| 13 | The 54,000 m filler for "no distance recorded" is an arbitrary notebook choice | Kept (changing it changes similarity scores); documented in the UI |

## 5. Decisions I need from you (nothing below was changed silently)
1. **Recommender weights**: notebook (30/20/8) or deployed app (0.5/0.8/1)? Currently the app default, with a toggle.
2. **Tuned model**: keep the exported `n_estimators=500` forest (current), or retrain with the GridSearchCV parameters?
3. **Price range**: keep showing the legacy ±0.22 band (labelled as non-statistical), or remove it entirely?
4. **Random seed**: I added `random_state=42` to the forest for reproducibility (the notebook had none). OK?

## 6. Change log (everything that differs from the original logic)
- `random_state=42` on the random forest.
- Model artifact `pipeline.pkl` → `pipeline.joblib` (compressed).
- Recommender artifacts: pickles → one `.npz`; self-exclusion by index instead of `[1:]` (same result).
- `distplot` → Plotly density histogram; `scatter_mapbox` → `scatter_map`; `groupby().mean()` restricted to numeric columns.
- Distances shown with one decimal.
