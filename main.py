import os
import joblib
import pandas as pd
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel

from database import init_db, get_connection
from live_ingestion import generate_food_sales_record, insert_food_sales_record, ingest_live_records
from preprocess import preprocess_data
from train import train_model, MODEL_PATH, FEATURE_COLUMNS
from drift_detection import run_drift_check
from auto_retrain import auto_retrain


app = FastAPI(
    title="Food Waste Prediction and Smart Inventory Optimization API",
    description="MLOps API for supermarket demand forecasting and food waste risk prediction",
    version="1.0"
)


class SalesEvent(BaseModel):
    product_name: str
    category: str
    store_id: int
    date: str
    day_of_week: int
    is_weekend: int
    is_holiday: int
    promotion: int
    temperature: float
    current_stock: int
    units_sold: int
    unit_price: float
    expiry_days: int
    waste_quantity: int
    source: str = "api"


class DemandPredictionInput(BaseModel):
    product_name: str
    category: str
    store_id: int
    day_of_week: int
    is_weekend: int
    is_holiday: int
    promotion: int
    temperature: float
    current_stock: int
    unit_price: float
    expiry_days: int


def simple_encode(value, mapping):
    return mapping.get(value, 0)


PRODUCT_MAP = {
    "Banana": 0, "Apple": 1, "Milk": 2, "Yogurt": 3,
    "Bread": 4, "Chicken": 5, "Salad": 6, "Tomato": 7
}

CATEGORY_MAP = {
    "Fruit": 0,
    "Dairy": 1,
    "Bakery": 2,
    "Meat": 3,
    "Vegetable": 4
}


def calculate_business_features(data):
    estimated_sales = max(1, data.current_stock * 0.5)

    stock_to_sales_ratio = data.current_stock / (estimated_sales + 1)
    is_high_stock = 1 if data.current_stock > 100 else 0
    is_low_demand = 1 if estimated_sales < 40 else 0
    short_expiry = 1 if data.expiry_days <= 3 else 0
    promotion_active = data.promotion

    waste_risk_score = (
        stock_to_sales_ratio * 0.4
        + is_high_stock * 0.2
        + is_low_demand * 0.2
        + short_expiry * 0.2
    )

    return {
        "stock_to_sales_ratio": stock_to_sales_ratio,
        "is_high_stock": is_high_stock,
        "is_low_demand": is_low_demand,
        "short_expiry": short_expiry,
        "promotion_active": promotion_active,
        "waste_risk_score": waste_risk_score
    }


def classify_waste_risk(predicted_demand, current_stock, expiry_days):
    overstock = max(0, current_stock - predicted_demand)

    if current_stock == 0:
        return "Low"

    overstock_ratio = overstock / current_stock

    if overstock_ratio > 0.4 or expiry_days <= 2:
        return "High"
    elif overstock_ratio > 0.2 or expiry_days <= 5:
        return "Medium"
    else:
        return "Low"


def make_recommendation(predicted_demand, current_stock, waste_risk_level):
    safety_stock = 10
    recommended_order_quantity = max(0, int(predicted_demand + safety_stock - current_stock))

    if waste_risk_level == "High":
        recommendation = "Reduce next order and consider discount/promotion"
    elif waste_risk_level == "Medium":
        recommendation = "Monitor inventory and avoid over-ordering"
    else:
        recommendation = "Keep normal order quantity"

    return recommended_order_quantity, recommendation


@app.on_event("startup")
def startup_event():
    init_db()


@app.get("/")
def root():
    return {
        "message": "Food Waste Prediction and Inventory Optimization API is running."
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/sales-event")
def sales_event(event: SalesEvent):
    record = event.dict()
    record["created_at"] = datetime.now().isoformat()
    insert_food_sales_record(record)

    return {
        "message": "Sales event stored successfully.",
        "record": record
    }


@app.post("/ingest-live")
def ingest_live(n: int = 100):
    ingest_live_records(n)
    return {
        "message": f"{n} live sales records ingested successfully."
    }


@app.get("/latest-sales")
def latest_sales(limit: int = 10):
    conn = get_connection()
    df = pd.read_sql_query(
        f"SELECT * FROM raw_food_sales ORDER BY id DESC LIMIT {limit}",
        conn
    )
    conn.close()

    return df.to_dict(orient="records")


@app.post("/run-pipeline")
def run_pipeline():
    df = preprocess_data()
    metrics = train_model()

    return {
        "message": "Pipeline completed successfully.",
        "processed_rows": len(df),
        "metrics": metrics
    }


@app.post("/predict-demand")
def predict_demand(data: DemandPredictionInput):
    if not os.path.exists(MODEL_PATH):
        return {
            "error": "Model not found. Run /run-pipeline first."
        }

    model = joblib.load(MODEL_PATH)
    business_features = calculate_business_features(data)

    input_dict = {
        "product_encoded": simple_encode(data.product_name, PRODUCT_MAP),
        "category_encoded": simple_encode(data.category, CATEGORY_MAP),
        "store_id": data.store_id,
        "day_of_week": data.day_of_week,
        "is_weekend": data.is_weekend,
        "is_holiday": data.is_holiday,
        "promotion": data.promotion,
        "temperature": data.temperature,
        "current_stock": data.current_stock,
        "unit_price": data.unit_price,
        "expiry_days": data.expiry_days,
        **business_features
    }

    input_df = pd.DataFrame([input_dict])[FEATURE_COLUMNS]
    predicted_demand = float(model.predict(input_df)[0])

    waste_risk_level = classify_waste_risk(
        predicted_demand,
        data.current_stock,
        data.expiry_days
    )

    recommended_order_quantity, recommendation = make_recommendation(
        predicted_demand,
        data.current_stock,
        waste_risk_level
    )

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO demand_prediction_logs (
        product_name, category, store_id, promotion, temperature,
        current_stock, expiry_days, predicted_demand, waste_risk_level,
        recommended_order_quantity, recommendation, created_at
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data.product_name,
        data.category,
        data.store_id,
        data.promotion,
        data.temperature,
        data.current_stock,
        data.expiry_days,
        predicted_demand,
        waste_risk_level,
        recommended_order_quantity,
        recommendation,
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()

    return {
        "predicted_demand": round(predicted_demand, 2),
        "current_stock": data.current_stock,
        "waste_risk_level": waste_risk_level,
        "recommended_order_quantity": recommended_order_quantity,
        "recommendation": recommendation
    }


@app.get("/prediction-logs")
def prediction_logs(limit: int = 20):
    conn = get_connection()
    df = pd.read_sql_query(
        f"SELECT * FROM demand_prediction_logs ORDER BY id DESC LIMIT {limit}",
        conn
    )
    conn.close()

    return df.to_dict(orient="records")


@app.get("/model-info")
def model_info():
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM model_registry ORDER BY id DESC LIMIT 1",
        conn
    )
    conn.close()

    if df.empty:
        return {"message": "No model registered yet."}

    return df.to_dict(orient="records")[0]


@app.post("/drift-check")
def drift_check():
    return run_drift_check()


@app.get("/drift-reports")
def drift_reports(limit: int = 20):
    conn = get_connection()
    df = pd.read_sql_query(
        f"SELECT * FROM drift_reports ORDER BY id DESC LIMIT {limit}",
        conn
    )
    conn.close()

    return df.to_dict(orient="records")


@app.post("/retrain")
def retrain():
    preprocess_data()
    metrics = train_model()

    return {
        "message": "Manual retraining completed.",
        "metrics": metrics
    }


@app.post("/auto-retrain")
def auto_retrain_endpoint():
    return auto_retrain()
