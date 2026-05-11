import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from database import get_connection, init_db
from preprocess import preprocess_data


MODEL_PATH = "models/demand_model.pkl"
FEATURES_PATH = "models/model_features.pkl"


FEATURE_COLUMNS = [
    "product_encoded",
    "category_encoded",
    "store_id",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "promotion",
    "temperature",
    "current_stock",
    "unit_price",
    "expiry_days",
    "stock_to_sales_ratio",
    "is_high_stock",
    "is_low_demand",
    "short_expiry",
    "promotion_active",
    "waste_risk_score"
]


def train_model():
    init_db()

    if not os.path.exists("data/processed_food_sales.csv"):
        df = preprocess_data()
    else:
        df = pd.read_csv("data/processed_food_sales.csv")

    X = df[FEATURE_COLUMNS]
    y = df["units_sold"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(FEATURE_COLUMNS, FEATURES_PATH)

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO model_registry (
        model_name, model_path, mae, rmse, r2, training_rows, created_at
    )
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        "RandomForestRegressor",
        MODEL_PATH,
        float(mae),
        float(rmse),
        float(r2),
        int(len(df)),
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()

    print("Model training completed.")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2:", round(r2, 2))

    return {
        "model_name": "RandomForestRegressor",
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "training_rows": len(df)
    }


if __name__ == "__main__":
    train_model()
