"""
utils.py — shared helpers for the House Price Prediction project.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR     = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "dataset" / "housing.csv"
MODEL_PATH   = ROOT_DIR / "models"  / "model.pkl"

# ── Constants ─────────────────────────────────────────────────────────────────
TARGET_COL    = "median_house_value"
RANDOM_STATE  = 42

OCEAN_PROXIMITY_OPTIONS = [
    "<1H OCEAN",
    "INLAND",
    "ISLAND",
    "NEAR BAY",
    "NEAR OCEAN",
]

FEATURE_COLUMNS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity",
]

# ── Logging ───────────────────────────────────────────────────────────────────

def get_logger(name: str = "house_price") -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray | pd.Series,
                    y_pred: np.ndarray) -> dict[str, float]:
    """Return RMSE, MAE, and R² rounded to 4 dp."""
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae":  round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2":   round(float(r2_score(y_true, y_pred)), 4),
    }


def fmt_currency(value: float) -> str:
    """Format a number as a US-dollar string, e.g. $342,500.00"""
    return f"${value:,.2f}"


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_raw_data(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Load the raw housing CSV and return a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Please place housing.csv in the dataset/ folder."
        )
    return pd.read_csv(path)


def split_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) by dropping the target column."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def build_input_row(
    longitude: float,
    latitude: float,
    housing_median_age: float,
    total_rooms: float,
    total_bedrooms: float | None,
    population: float,
    households: float,
    median_income: float,
    ocean_proximity: str,
) -> pd.DataFrame:
    """
    Build a single-row DataFrame ready for pipeline.predict().
    total_bedrooms may be None / np.nan — the pipeline will impute it.
    """
    return pd.DataFrame([{
        "longitude":          longitude,
        "latitude":           latitude,
        "housing_median_age": housing_median_age,
        "total_rooms":        total_rooms,
        "total_bedrooms":     total_bedrooms if total_bedrooms is not None else np.nan,
        "population":         population,
        "households":         households,
        "median_income":      median_income,
        "ocean_proximity":    ocean_proximity,
    }])
