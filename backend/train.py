"""
train.py — trains the HistGradientBoosting pipeline and saves model.pkl.

Usage:
    python -m backend.train               # uses default paths from utils.py
    python -m backend.train --csv path/to/housing.csv
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.utils import (
    DATASET_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COL,
    compute_metrics,
    get_logger,
    load_raw_data,
    split_X_y,
)

logger = get_logger("train")


# ── Pipeline factory ──────────────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
    """
    Return a sklearn Pipeline with:
      - median imputation + standard scaling for numerical features
      - most-frequent imputation + one-hot encoding for categorical features
      - Tuned HistGradientBoostingRegressor (best params from notebook GridSearchCV)
    """
    numerical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot",  OneHotEncoder(handle_unknown="ignore")),
    ])

    # NOTE: feature names are resolved at fit-time from the training DataFrame
    preprocess = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, _NUM_PLACEHOLDER),
            ("cat", categorical_transformer, _CAT_PLACEHOLDER),
        ],
        remainder="drop",
    )

    model = HistGradientBoostingRegressor(
        l2_regularization=0.1,
        learning_rate=0.1,
        max_depth=None,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocess", preprocess),
        ("model",      model),
    ])


# placeholder lists — replaced with actual column names after EDA
_NUM_PLACEHOLDER = [
    "longitude", "latitude", "housing_median_age",
    "total_rooms", "total_bedrooms", "population",
    "households", "median_income",
]
_CAT_PLACEHOLDER = ["ocean_proximity"]


def _build_fitted_pipeline(X_train: pd.DataFrame) -> Pipeline:
    """
    Build pipeline with correct numerical / categorical column lists
    inferred from X_train dtypes (mirrors the notebook exactly).
    """
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    numerical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot",  OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocess = ColumnTransformer([
        ("num", numerical_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ])

    model = HistGradientBoostingRegressor(
        l2_regularization=0.1,
        learning_rate=0.1,
        max_depth=None,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocess", preprocess),
        ("model",      model),
    ])


# ── Cross-validation helper ───────────────────────────────────────────────────

def run_cv(pipeline: Pipeline,
           X_train: pd.DataFrame,
           y_train: pd.Series,
           n_splits: int = 5) -> dict[str, float]:
    """Return mean CV RMSE, MAE, and R² over k folds."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        pipeline, X_train, y_train,
        cv=cv,
        scoring={
            "neg_rmse": "neg_root_mean_squared_error",
            "neg_mae":  "neg_mean_absolute_error",
            "r2":       "r2",
        },
        n_jobs=-1,
    )
    return {
        "cv_rmse": round(-scores["test_neg_rmse"].mean(), 4),
        "cv_mae":  round(-scores["test_neg_mae"].mean(), 4),
        "cv_r2":   round( scores["test_r2"].mean(), 4),
    }


# ── Main training function ────────────────────────────────────────────────────

def train(
    csv_path: Path | str = DATASET_PATH,
    model_save_path: Path | str = MODEL_PATH,
    run_cross_val: bool = True,
    n_cv_splits: int = 5,
) -> dict:
    """
    Full training pipeline:
      1. Load data
      2. Train/test split
      3. (Optional) Cross-validation
      4. Fit on full training set
      5. Evaluate on held-out test set
      6. Persist model to disk

    Returns a result dict with train/test metrics and (optionally) CV metrics.
    """
    t0 = time.time()
    logger.info("Loading data from %s", csv_path)
    df = load_raw_data(csv_path)
    logger.info("Dataset shape: %s", df.shape)

    X, y = split_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    logger.info("Train: %d rows | Test: %d rows", len(X_train), len(X_test))

    pipeline = _build_fitted_pipeline(X_train)

    result: dict = {}

    # ── Cross-validation ──────────────────────────────────────────────────────
    if run_cross_val:
        logger.info("Running %d-fold cross-validation …", n_cv_splits)
        cv_metrics = run_cv(pipeline, X_train, y_train, n_cv_splits)
        logger.info(
            "CV  → RMSE: %.0f | MAE: %.0f | R²: %.4f",
            cv_metrics["cv_rmse"], cv_metrics["cv_mae"], cv_metrics["cv_r2"],
        )
        result["cv"] = cv_metrics

    # ── Final fit ─────────────────────────────────────────────────────────────
    logger.info("Fitting model on full training set …")
    pipeline.fit(X_train, y_train)

    # ── Train metrics ─────────────────────────────────────────────────────────
    train_pred   = pipeline.predict(X_train)
    train_m      = compute_metrics(y_train, train_pred)
    logger.info(
        "Train → RMSE: %.0f | MAE: %.0f | R²: %.4f",
        train_m["rmse"], train_m["mae"], train_m["r2"],
    )
    result["train"] = train_m

    # ── Test metrics ──────────────────────────────────────────────────────────
    test_pred = pipeline.predict(X_test)
    test_m    = compute_metrics(y_test, test_pred)
    logger.info(
        "Test  → RMSE: %.0f | MAE: %.0f | R²: %.4f",
        test_m["rmse"], test_m["mae"], test_m["r2"],
    )
    result["test"] = test_m

    # ── Save model ────────────────────────────────────────────────────────────
    save_path = Path(model_save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(pipeline, f)
    logger.info("Model saved → %s", save_path)

    result["model_path"] = str(save_path)
    result["elapsed_s"]  = round(time.time() - t0, 2)
    logger.info("Training complete in %.1f s", result["elapsed_s"])
    return result


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train House Price model")
    parser.add_argument("--csv",   default=str(DATASET_PATH), help="Path to housing.csv")
    parser.add_argument("--out",   default=str(MODEL_PATH),   help="Where to save model.pkl")
    parser.add_argument("--no-cv", action="store_true",       help="Skip cross-validation")
    parser.add_argument("--folds", type=int, default=5,       help="CV folds (default 5)")
    args = parser.parse_args()

    results = train(
        csv_path=args.csv,
        model_save_path=args.out,
        run_cross_val=not args.no_cv,
        n_cv_splits=args.folds,
    )
    print("\n=== Training Summary ===")
    for section, vals in results.items():
        if isinstance(vals, dict):
            print(f"\n[{section.upper()}]")
            for k, v in vals.items():
                print(f"  {k}: {v}")
        else:
            print(f"{section}: {vals}")
