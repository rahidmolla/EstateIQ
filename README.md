# 🏙️ Gurgaon Real Estate Intelligence

AI-powered property analytics, price prediction and recommendation platform built with **Python + Streamlit**.
It combines a data-science capstone (notebooks) and a small Streamlit app into one project, keeping the original
algorithms and code so every part can be explained in an interview.

> **Status (honest):** the data pipeline, trained model, recommender and the logic of every page were executed and
> tested. The pages were run against a stand-in for Streamlit/Plotly because the build environment had no
> internet; **the first real `streamlit run Home.py` is yours to do** (see *Testing* for the AppTest suite that
> checks it). Deployment to Streamlit Community Cloud has **not** been done — see *Deployment*.

## Features
| Page | What it does |
|---|---|
| **Home** | Overview with statistics computed from the data, module navigation |
| **Price Prediction** | 12-input form → price in Crores from a Random Forest pipeline; real model metrics; audit of the old ±0.22 Cr band |
| **Market Analytics** | Sector price/sq.ft., Gurgaon map, area vs price, flat vs house, BHK charts, price distribution, word cloud, filters, data-driven observations |
| **Property Recommendation** | Top-N similar projects (TF-IDF + one-hot + location, cosine similarity), score breakdown, comparison table, radius search around landmarks |
| **Dataset Explorer** | Preview, schema, missing values, duplicates, statistics, categorical counts, correlation heatmap, CSV download |
| **ML Workflow** | The 12 stages of the capstone, real evaluation numbers and the notebook's model-comparison results |
| **Resume & Portfolio** | Profile from `config/profile.json`, optional PDF resume upload/preview/download |

## Technology
Python · Streamlit · Pandas · NumPy · Scikit-learn (RandomForestRegressor, LinearRegression in notebooks,
GridSearchCV, KFold, ColumnTransformer, Pipeline, StandardScaler, OneHotEncoder, OrdinalEncoder, TfidfVectorizer,
cosine_similarity) · Plotly · Matplotlib · WordCloud · joblib/pickle · pypdf

## Architecture
```
gurgaon-real-estate-intelligence/
├── Home.py                     # landing page
├── pages/                      # one file per page (UI only)
├── src/
│   ├── config.py               # paths, column lists, recommender weights
│   ├── preprocessing.py        # CSV loading + original text parsers (recommender data)
│   ├── feature_engineering.py  # original luxury/floor binning, furnishing map
│   ├── model_training.py       # original pipeline, evaluation, saves models/ (run offline)
│   ├── prediction.py           # load model, validate inputs, predict
│   ├── recommendation.py       # original recommender (build / save / load / recommend)
│   ├── analytics.py            # Plotly figures + data-driven observations
│   └── utils.py                # Streamlit CSS, cached loaders (no ML logic)
├── models/                     # pipeline.joblib, df.pkl, metrics.json, recommender.npz
├── datasets/                   # CSVs used by the app
├── config/profile.json         # YOUR details for the portfolio page (empty by default)
├── tests/                      # pytest tests
├── AUDIT.md                    # inventory, findings, open decisions, change log
└── .streamlit/config.toml
```
Data flow: `datasets/*.csv → src/model_training.py → models/ → src/prediction.py → pages/1_…`.
Pages never train a model; they only load saved artifacts (cached with `st.cache_resource`).

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run Home.py
```
All paths are relative to the project folder, so no Windows-specific paths are needed.

## Model training (reproducible)
The repo already contains trained artifacts. To rebuild them (≈75 s):
```bash
python -m src.model_training          # fits the model, writes models/pipeline.joblib, df.pkl, metrics.json
python -m src.model_training --tune   # also runs GridSearchCV (slow; result is only reported, not used)
python -m src.recommendation          # rebuilds models/recommender.npz from datasets/appartments.csv
```
The pipeline is exactly the notebook's export: `StandardScaler` (5 numeric columns) + `OrdinalEncoder` (7 categorical
columns) + `OneHotEncoder(drop='first')` (sector, agePossession) → `RandomForestRegressor(n_estimators=500)`,
target `np.log1p(price)`, prediction `np.expm1`.
**Re-run training if you change the scikit-learn version** — a saved model must be loaded by the same version.

Results on this dataset (written to `models/metrics.json`): 10-fold CV R² 0.891 ± 0.018 (log price) ·
hold-out MAE 0.49 Cr on 711 unseen rows.

## Datasets
| File | Rows | Source |
|---|---|---|
| `gurgaon_properties_post_feature_selection_v2.csv` | 3,554 | final model data from the capstone notebooks (99acres listings) |
| `data_viz1.csv` | 3,329 | same listings + sector coordinates (listings in sectors with no coordinates are absent) |
| `appartments.csv` | 247 (246 used) | apartment project facilities, nearby places, price details |
| `latlong.csv` | 129 | sector coordinates |
| `feature_text.txt` | — | amenity text for the word cloud |
| `notebook_model_comparison.csv` | 44 | results copied from the `model-selection` notebook outputs |

## Testing
```bash
pip install -r requirements-dev.txt
pytest -q
```
Covers data schema and error handling, model loading/corruption, prediction schema and validation, recommender
correctness (including equality with the original pickles when `ORIGINAL_PICKLES_DIR` is set), Plotly figure
creation, and Streamlit page smoke tests (`streamlit.testing.v1.AppTest`).

## Deployment
**GitHub**
```bash
git init && git add . && git commit -m "Gurgaon Real Estate Intelligence"
git branch -M main
git remote add origin https://github.com/<you>/gurgaon-real-estate-intelligence.git
git push -u origin main
```
The largest file is `models/pipeline.joblib` (~35 MB), below GitHub's 100 MB limit (GitHub warns above 50 MB).
`.gitignore` excludes virtual environments, caches, secrets and `private/` (local resume copy).

**Streamlit Community Cloud**
1. Go to share.streamlit.io → *New app* → pick the repository, branch `main`, main file `Home.py`.
2. Choose Python 3.12 under *Advanced settings* (the versions in `requirements.txt` were tested on 3.12).
3. Deploy, then open every page once to confirm it loads.

**Resume on the deployed site:** the cloud file system is temporary, so uploads last only for a visitor's session.
Do not commit a personal PDF to a public repository; link to one you choose to publish instead.

Deployment has not been performed by the author of this code; it is complete only after step 3 succeeds.

## Limitations
- Price predictions come from ~3.5k scraped listings from one portal at one point in time; they are estimates, not valuations.
- A Random Forest cannot extrapolate beyond the training range (the form warns about this).
- No validated uncertainty interval exists; the app shows the empirical hold-out error instead.
- The two recommender weight sets give different results (see `AUDIT.md`); the choice is pending.
- Sectors without coordinates are missing from the map.
- Recommendations cover 246 apartment projects, not individual listings.

## Future improvements
Apply the tuned hyper-parameters (after deciding with the project owner), add a validated interval (e.g. quantile
regression or conformal prediction), refresh the data, add SHAP explanations, re-create the missing coordinates properly.

## Interview cheat sheet
- **Why `log1p` on price?** Prices are right-skewed; log makes errors relative and stabilises variance. `expm1` reverses it.
- **Why a `Pipeline` + `ColumnTransformer`?** Training and prediction share identical preprocessing; no data leakage in CV.
- **Why Random Forest?** Best family in the notebook's comparison of 11 algorithms; handles non-linear effects and mixed features.
- **Why `OrdinalEncoder` + one-hot?** Ordinal gives trees a compact numeric code; one-hot for sector/age gives the model separate indicators.
- **Why K-fold?** A mean of 10 validation scores is a steadier estimate than one split.
- **Recommender?** TF-IDF turns amenity text into weighted vectors; one-hot + scaling makes project structure comparable;
  cosine similarity compares direction, not size; a weighted sum merges the three views.
- **Why not retrain in Streamlit?** Training is offline; the app loads a cached artifact.
# EstateIQ
