"""
backend package — House Price Prediction

Public exports:
    HousePricePredictor   inference wrapper
    train                 full training pipeline
    compute_metrics       RMSE / MAE / R² helper
    fmt_currency          USD formatter
    DATASET_PATH          default path to housing.csv
    MODEL_PATH            default path to model.pkl
    OCEAN_PROXIMITY_OPTIONS  valid ocean_proximity categories
"""

from backend.predictor import HousePricePredictor
from backend.train import train
from backend.utils import (
    DATASET_PATH,
    MODEL_PATH,
    OCEAN_PROXIMITY_OPTIONS,
    compute_metrics,
    fmt_currency,
)

__all__ = [
    "HousePricePredictor",
    "train",
    "compute_metrics",
    "fmt_currency",
    "DATASET_PATH",
    "MODEL_PATH",
    "OCEAN_PROXIMITY_OPTIONS",
]
