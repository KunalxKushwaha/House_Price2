"""
predictor.py — model loading and single-row inference.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from backend.utils import (
    MODEL_PATH,
    build_input_row,
    fmt_currency,
    get_logger,
)

logger = get_logger("predictor")


class HousePricePredictor:
    """
    Thin wrapper around the persisted sklearn Pipeline.

    Usage:
        predictor = HousePricePredictor()          # lazy-loads on first call
        price = predictor.predict(longitude=-122.23, ..., ocean_proximity="NEAR BAY")
        print(price)   # float: predicted median_house_value in USD
    """

    def __init__(self, model_path: Path | str = MODEL_PATH) -> None:
        self._model_path = Path(model_path)
        self._pipeline   = None   # loaded lazily

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def model_path(self) -> Path:
        return self._model_path

    def load(self) -> None:
        """Explicitly load the model from disk."""
        if not self._model_path.exists():
            raise FileNotFoundError(
                f"No trained model found at '{self._model_path}'.\n"
                "Run Training first (sidebar → ⚙ Train Model)."
            )
        with open(self._model_path, "rb") as f:
            self._pipeline = pickle.load(f)
        logger.info("Model loaded from %s", self._model_path)

    def _ensure_loaded(self) -> None:
        if self._pipeline is None:
            self.load()

    def predict(
        self,
        longitude: float,
        latitude: float,
        housing_median_age: float,
        total_rooms: float,
        total_bedrooms: float | None,
        population: float,
        households: float,
        median_income: float,
        ocean_proximity: str,
    ) -> float:
        """
        Return the predicted median house value (USD) for a single property.

        Parameters mirror the dataset columns exactly.
        total_bedrooms may be None or np.nan — the pipeline will impute it.
        """
        self._ensure_loaded()

        row = build_input_row(
            longitude=longitude,
            latitude=latitude,
            housing_median_age=housing_median_age,
            total_rooms=total_rooms,
            total_bedrooms=total_bedrooms,
            population=population,
            households=households,
            median_income=median_income,
            ocean_proximity=ocean_proximity,
        )

        price = float(self._pipeline.predict(row)[0])
        logger.debug("Predicted price: %s", fmt_currency(price))
        return price

    def predict_from_dict(self, data: dict) -> float:
        """Convenience wrapper that accepts a plain dictionary of feature values."""
        return self.predict(
            longitude          = data["longitude"],
            latitude           = data["latitude"],
            housing_median_age = data["housing_median_age"],
            total_rooms        = data["total_rooms"],
            total_bedrooms     = data.get("total_bedrooms"),
            population         = data["population"],
            households         = data["households"],
            median_income      = data["median_income"],
            ocean_proximity    = data["ocean_proximity"],
        )

    def reload(self) -> None:
        """Force reload from disk (useful after retraining)."""
        self._pipeline = None
        self.load()
