"""
Model training  --  run once, offline:

    python -m src.model_training            # trains + saves models/pipeline.joblib, df.pkl, metrics.json
    python -m src.model_training --tune     # also runs the GridSearchCV step (slow)

ORIGINAL LOGIC from model-selection.ipynb ("Exporting the model" section):
  * features X = every column except 'price'
  * target     y = np.log1p(price)
  * ColumnTransformer:
        StandardScaler      on bedRoom, bathroom, built_up_area, servant room, store room
        OrdinalEncoder      on the 7 categorical columns
        OneHotEncoder(drop='first') on sector, agePossession
  * Pipeline(preprocessor -> RandomForestRegressor(n_estimators=500))
  * evaluation: 10-fold KFold(shuffle=True, random_state=42) R2, and an 80/20
    train_test_split(random_state=42) MAE after np.expm1

NEW CODE: metrics saving, the +/-0.22 Cr band audit, the CLI, and
random_state=42 on the forest so results are reproducible.
"""
import argparse
import json
import pickle
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src import config
from src.feature_engineering import map_furnishing_type
from src.preprocessing import load_csv


def load_training_data(path=config.MODEL_DATA_CSV):
    """Read the post-feature-selection dataset and split into X, y (log1p target)."""
    df = load_csv(path, required_columns=config.FEATURE_COLUMNS + [config.TARGET_COLUMN])
    df = map_furnishing_type(df)                       # 0/1/2 -> text (original)
    X = df.drop(columns=[config.TARGET_COLUMN])[config.FEATURE_COLUMNS]
    y = df[config.TARGET_COLUMN]
    y_transformed = np.log1p(y)                        # original target transformation
    return X, y, y_transformed


def build_preprocessor():
    """The exported ColumnTransformer from the notebook (cell 76)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), config.NUMERIC_COLUMNS),
            ("cat", OrdinalEncoder(), config.ORDINAL_COLUMNS),
            ("cat1", OneHotEncoder(drop="first", sparse_output=False), config.ONE_HOT_COLUMNS),
        ],
        remainder="passthrough",
    )


def build_pipeline(n_estimators=500, random_state=42):
    """Pipeline(preprocessor -> RandomForestRegressor). n_estimators=500 as exported."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)),
    ])


def evaluate_pipeline(X, y, y_transformed):
    """Original evaluation recipe + an audit of the app's fixed +/-0.22 Cr band."""
    # 1) 10-fold cross validation, R2 on the log1p target (as in the notebook)
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    scores = cross_val_score(build_pipeline(), X, y_transformed, cv=kfold, scoring="r2", n_jobs=-1)

    # 2) 80/20 hold-out, MAE in Crores after expm1 (as in the notebook)
    X_train, X_test, y_train, y_test = train_test_split(X, y_transformed, test_size=0.2, random_state=42)
    holdout_pipe = build_pipeline().fit(X_train, y_train)
    pred_cr = np.expm1(holdout_pipe.predict(X_test))
    true_cr = np.expm1(y_test)
    abs_err = np.abs(pred_cr - true_cr)

    return {
        "cv_folds": 10,
        "cv_r2_mean_log_target": float(scores.mean()),
        "cv_r2_std_log_target": float(scores.std()),
        "holdout_test_size": 0.2,
        "holdout_n_test": int(len(y_test)),
        "holdout_mae_crore": float(mean_absolute_error(true_cr, pred_cr)),
        "holdout_r2_log_target": float(r2_score(y_test, holdout_pipe.predict(X_test))),
        "holdout_r2_crore": float(r2_score(true_cr, pred_cr)),
        # Audit of the original app's "prediction +/- 0.22 Cr" statement:
        "band_audit": {
            "band_crore": config.ORIGINAL_APP_BAND_CR,
            "share_of_test_rows_within_band": float((abs_err <= config.ORIGINAL_APP_BAND_CR).mean()),
            "median_abs_error_crore": float(np.median(abs_err)),
            "p80_abs_error_crore": float(np.percentile(abs_err, 80)),
            "p95_abs_error_crore": float(np.percentile(abs_err, 95)),
        },
    }


def run_grid_search(X, y_transformed):
    """
    OPTIONAL (slow). Same idea as the notebook's GridSearchCV cell, run on the
    exported preprocessor. The notebook's grid also had max_features='auto',
    which newer scikit-learn removed for regressors (it meant 'all features'),
    so it is replaced by 1.0, which is the same thing.
    """
    param_grid = {
        "regressor__n_estimators": [50, 100, 200, 300],
        "regressor__max_depth": [None, 10, 20, 30],
        "regressor__max_samples": [0.1, 0.25, 0.5, 1.0],
        "regressor__max_features": [1.0, "sqrt"],
    }
    pipe = Pipeline([("preprocessor", build_preprocessor()),
                     ("regressor", RandomForestRegressor(random_state=42))])
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    search = GridSearchCV(pipe, param_grid, cv=kfold, scoring="r2", n_jobs=-1, verbose=1)
    search.fit(X, y_transformed)
    return {"best_params": {k: (v if not isinstance(v, np.generic) else v.item())
                            for k, v in search.best_params_.items()},
            "best_cv_r2": float(search.best_score_)}


def train_and_save(tune=False, skip_cv=False):
    start = time.time()
    X, y, y_transformed = load_training_data()
    print(f"Loaded {len(X)} rows, {X.shape[1]} features")

    metrics = {}
    if not skip_cv:
        print("Evaluating (10-fold CV + hold-out)... this takes a minute")
        metrics = evaluate_pipeline(X, y, y_transformed)
    if tune:
        print("Running GridSearchCV (slow)...")
        metrics["grid_search"] = run_grid_search(X, y_transformed)

    # Final model is fitted on ALL rows, exactly like the notebook.
    pipeline = build_pipeline().fit(X, y_transformed)

    config.MODELS_DIR.mkdir(exist_ok=True)
    # joblib with zlib compression keeps the 500-tree forest at ~35 MB instead of ~146 MB
    joblib.dump(pipeline, config.PIPELINE_FILE, compress=("zlib", 3))
    with open(config.DF_PKL, "wb") as f:       # df.pkl = X, used to fill the form dropdowns
        pickle.dump(X, f)

    metrics["trained_with"] = {
        "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
        "numpy": np.__version__, "python": platform.python_version(),
        "n_rows": int(len(X)), "model": "RandomForestRegressor(n_estimators=500, random_state=42)",
    }
    with open(config.METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Done in {time.time() - start:.0f}s -> {config.MODELS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the price-prediction pipeline.")
    parser.add_argument("--tune", action="store_true", help="also run GridSearchCV (slow)")
    parser.add_argument("--skip-cv", action="store_true", help="skip evaluation, only fit + save")
    args = parser.parse_args()
    train_and_save(tune=args.tune, skip_cv=args.skip_cv)
