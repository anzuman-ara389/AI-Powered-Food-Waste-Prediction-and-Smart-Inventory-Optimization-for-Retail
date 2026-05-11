import requests
import streamlit as st
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Food Waste Prediction Dashboard",
    layout="wide"
)

st.title("AI-Powered Food Waste Prediction and Smart Inventory Optimization")
st.write("This dashboard predicts product demand and gives inventory recommendations for supermarkets.")

menu = st.sidebar.selectbox(
    "Select Page",
    [
        "Predict Demand",
        "Latest Sales",
        "Prediction Logs",
        "Model Info",
        "Drift Reports",
        "Run Pipeline"
    ]
)

if menu == "Predict Demand":
    st.header("Predict Product Demand")

    col1, col2 = st.columns(2)

    with col1:
        product_name = st.selectbox("Product Name", ["Banana", "Apple", "Milk", "Yogurt", "Bread", "Chicken", "Salad", "Tomato"])
        category = st.selectbox("Category", ["Fruit", "Dairy", "Bakery", "Meat", "Vegetable"])
        store_id = st.number_input("Store ID", min_value=1, max_value=10, value=1)
        day_of_week = st.selectbox("Day of Week", [0, 1, 2, 3, 4, 5, 6])
        is_weekend = 1 if day_of_week in [5, 6] else 0

    with col2:
        is_holiday = st.selectbox("Is Holiday?", [0, 1])
        promotion = st.selectbox("Promotion Active?", [0, 1])
        temperature = st.number_input("Temperature", value=18.0)
        current_stock = st.number_input("Current Stock", min_value=0, value=100)
        unit_price = st.number_input("Unit Price", min_value=0.0, value=5.0)
        expiry_days = st.number_input("Expiry Days", min_value=1, value=5)

    if st.button("Predict Demand"):
        payload = {
            "product_name": product_name,
            "category": category,
            "store_id": store_id,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "promotion": promotion,
            "temperature": temperature,
            "current_stock": current_stock,
            "unit_price": unit_price,
            "expiry_days": expiry_days
        }

        response = requests.post(f"{API_URL}/predict-demand", json=payload)

        if response.status_code == 200:
            result = response.json()

            if "error" in result:
                st.error(result["error"])
            else:
                st.success("Prediction completed successfully.")

                c1, c2, c3 = st.columns(3)
                c1.metric("Predicted Demand", result["predicted_demand"])
                c2.metric("Current Stock", result["current_stock"])
                c3.metric("Waste Risk", result["waste_risk_level"])

                st.subheader("Recommendation")
                st.write(result["recommendation"])
                st.write("Recommended order quantity:", result["recommended_order_quantity"])
        else:
            st.error("API error. Make sure FastAPI is running.")

elif menu == "Latest Sales":
    st.header("Latest Sales Records")
    response = requests.get(f"{API_URL}/latest-sales?limit=50")
    if response.status_code == 200:
        st.dataframe(pd.DataFrame(response.json()))
    else:
        st.error("Could not load latest sales.")

elif menu == "Prediction Logs":
    st.header("Prediction Logs")
    response = requests.get(f"{API_URL}/prediction-logs?limit=50")
    if response.status_code == 200:
        st.dataframe(pd.DataFrame(response.json()))
    else:
        st.error("Could not load prediction logs.")

elif menu == "Model Info":
    st.header("Model Information")
    response = requests.get(f"{API_URL}/model-info")
    if response.status_code == 200:
        st.json(response.json())
    else:
        st.error("Could not load model info.")

elif menu == "Drift Reports":
    st.header("Drift Reports")
    response = requests.get(f"{API_URL}/drift-reports?limit=50")
    if response.status_code == 200:
        st.dataframe(pd.DataFrame(response.json()))
    else:
        st.error("Could not load drift reports.")

elif menu == "Run Pipeline":
    st.header("Run MLOps Pipeline")

    if st.button("Ingest Live Data"):
        response = requests.post(f"{API_URL}/ingest-live?n=200")
        st.json(response.json())

    if st.button("Run Preprocessing + Training"):
        response = requests.post(f"{API_URL}/run-pipeline")
        st.json(response.json())

    if st.button("Run Drift Check"):
        response = requests.post(f"{API_URL}/drift-check")
        st.json(response.json())

    if st.button("Auto Retrain"):
        response = requests.post(f"{API_URL}/auto-retrain")
        st.json(response.json())
