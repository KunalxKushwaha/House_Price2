# 🏡 House Price Prediction

A production-ready machine-learning project that predicts **California median house values** using a tuned **HistGradientBoostingRegressor** pipeline built with scikit-learn, with a Streamlit frontend.

---

## Project Structure

```
house_price_prediction/
├── backend/
│   ├── __init__.py        # Package exports
│   ├── predictor.py       # Model loading & inference
│   ├── train.py           # Training script
│   └── utils.py           # Shared helpers, paths, metrics
│
├── dataset/
│   └── housing.csv        ← Place your dataset here
│
├── frontend/
│   └── app.py             # Streamlit UI
│
├── models/
│   └── model.pkl          ← Auto-generated after training
│
├── notebooks/
│   └── house-price.ipynb  # Original EDA & modelling notebook
│
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add the dataset

Download the California Housing dataset (`housing.csv`) and place it in the `dataset/` folder.

The CSV must contain these columns:

| Column | Description |
|---|---|
| `longitude` | How far west (more negative = further west) |
| `latitude` | How far north |
| `housing_median_age` | Median age of houses in the block |
| `total_rooms` | Total rooms across all households |
| `total_bedrooms` | Total bedrooms (can have nulls — auto-imputed) |
| `population` | Total residents |
| `households` | Number of households |
| `median_income` | Median income (×$10k) |
| `ocean_proximity` | One of: `<1H OCEAN`, `INLAND`, `ISLAND`, `NEAR BAY`, `NEAR OCEAN` |
| `median_house_value` | **Target variable** |

### 3. Run the Streamlit app

```bash
streamlit run frontend/app.py
```

The app will open in your browser at `http://localhost:8501`.

### 4. Train the model

In the app sidebar, click **🚀 Train Model**. This will:
- Load `dataset/housing.csv`
- Run 80/20 train-test split
- (Optionally) run 5-fold cross-validation
- Fit the tuned HistGradientBoosting pipeline
- Save `models/model.pkl`
- Display RMSE, MAE, and R² metrics

---

## Training from the CLI

```bash
# Default paths
python -m backend.train

# Custom paths
python -m backend.train --csv path/to/housing.csv --out models/model.pkl

# Skip cross-validation (faster)
python -m backend.train --no-cv
```

---

## Model Details

| Component | Choice |
|---|---|
| Algorithm | `HistGradientBoostingRegressor` |
| Numerical preprocessing | Median imputation → Standard scaling |
| Categorical preprocessing | Most-frequent imputation → One-hot encoding |
| learning_rate | 0.1 |
| max_leaf_nodes | 63 |
| min_samples_leaf | 20 |
| l2_regularization | 0.1 |
| max_depth | None |
| random_state | 42 |

Best hyperparameters were selected via `GridSearchCV` with 5-fold CV using `neg_root_mean_squared_error` as the scoring metric.

### Typical Performance

| Split | RMSE | MAE | R² |
|---|---|---|---|
| Cross-val | ~$47k | ~$32k | ~0.83 |
| Test set | ~$47k | ~$33k | ~0.83 |

---

## Inference (Python API)

```python
from backend import HousePricePredictor

predictor = HousePricePredictor()   # loads models/model.pkl

price = predictor.predict(
    longitude=-122.23,
    latitude=37.88,
    housing_median_age=41,
    total_rooms=880,
    total_bedrooms=129,
    population=322,
    households=126,
    median_income=8.3252,
    ocean_proximity="NEAR BAY",
)

print(f"Predicted price: ${price:,.2f}")
```

---

## Dataset Source

California Housing Dataset — originally from the 1990 US Census.  
Available on [Kaggle](https://www.kaggle.com/datasets/camnugent/california-housing-prices) or via `sklearn.datasets.fetch_california_housing` (note: the sklearn version has no `ocean_proximity` column — use the Kaggle CSV).

---

## Possible Improvements

- Feature engineering: `rooms_per_household`, `bedrooms_per_room`, `population_per_household`
- Log-transform on the target (`median_house_value`)
- Try XGBoost or LightGBM
- Spatial cross-validation (grouped by geography)
- SHAP values for feature explainability

## Made with 💖 by Kunal Kushwaha