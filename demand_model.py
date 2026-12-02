import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_sim import generate_historical_dataset


FEATURE_COLS = [
    "flight_code",
    "cabin_class",
    "days_to_departure",
    "cabin_capacity",
    "seats_left",
    "competitor_price",
    "season_factor",
    "elasticity",
    "offered_price",
]
TARGET_COL = "realized_sales"


def train_demand_model(df: pd.DataFrame | None = None):
    """Talep tahmin modelini egitir ve degerlendirme metriklerini dondurur."""
    if df is None:
        df = generate_historical_dataset()

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    categorical_cols = ["flight_code", "cabin_class"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        remainder="passthrough",
    )

    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.06,
        max_depth=6,
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = np.clip(pipeline.predict(X_test), 0.0, None)

    metrics = {
        "mae": round(float(mean_absolute_error(y_test, preds)), 3),
        "r2": round(float(r2_score(y_test, preds)), 3),
    }
    return pipeline, metrics


def predict_demand(
    pipeline,
    flight_code: str,
    cabin_class: str,
    days_to_departure: int,
    cabin_capacity: int,
    seats_left: int,
    competitor_price: float,
    season_factor: float,
    elasticity: float,
    offered_prices: np.ndarray,
) -> np.ndarray:
    """Verilen fiyat dizisi icin beklenen satisi tahmin eder."""
    rows = []
    for price in offered_prices:
        rows.append({
            "flight_code": flight_code,
            "cabin_class": cabin_class,
            "days_to_departure": int(days_to_departure),
            "cabin_capacity": int(cabin_capacity),
            "seats_left": min(int(seats_left), int(cabin_capacity)),
            "competitor_price": float(competitor_price),
            "season_factor": float(season_factor),
            "elasticity": float(elasticity),
            "offered_price": float(price),
        })

    grid_df = pd.DataFrame(rows, columns=FEATURE_COLS)
    preds = pipeline.predict(grid_df)
    return np.clip(preds, 0.0, float(seats_left))


if __name__ == "__main__":
    model_pipe, test_metrics = train_demand_model()
    print("Model egitildi. Metrikler:", test_metrics)