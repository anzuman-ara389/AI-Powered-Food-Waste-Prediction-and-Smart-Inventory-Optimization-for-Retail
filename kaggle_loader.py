import pandas as pd
from datetime import datetime
from database import get_connection, init_db


def load_walmart_data():
    init_db()

    train_df = pd.read_csv("data/train.csv")
    features_df = pd.read_csv("data/features.csv")
    stores_df = pd.read_csv("data/stores.csv")

    df = train_df.merge(
        features_df,
        on=["Store", "Date", "IsHoliday"],
        how="left"
    )

    df = df.merge(
        stores_df,
        on="Store",
        how="left"
    )

    df["Date"] = pd.to_datetime(df["Date"])

    df["day_of_week"] = df["Date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    df["product_name"] = "Dept_" + df["Dept"].astype(str)
    df["category"] = df["Type"]

    df["store_id"] = df["Store"]
    df["date"] = df["Date"].astype(str)

    df["promotion"] = (
        (df["MarkDown1"].fillna(0) > 0)
        .astype(int)
    )

    df["temperature"] = df["Temperature"].fillna(20)

    df["units_sold"] = (
        df["Weekly_Sales"] / 10
    ).astype(int)

    df["current_stock"] = (
        df["units_sold"] + 20
    )

    df["unit_price"] = 10.0

    df["expiry_days"] = 5

    df["waste_quantity"] = (
        df["current_stock"] - df["units_sold"]
    ).clip(lower=0)

    df["is_holiday"] = df["IsHoliday"].astype(int)

    df["source"] = "walmart_kaggle_dataset"

    df["created_at"] = datetime.now().isoformat()

    final_df = df[[
        "product_name",
        "category",
        "store_id",
        "date",
        "day_of_week",
        "is_weekend",
        "is_holiday",
        "promotion",
        "temperature",
        "current_stock",
        "units_sold",
        "unit_price",
        "expiry_days",
        "waste_quantity",
        "source",
        "created_at"
    ]]

    conn = get_connection()

    conn.execute("DELETE FROM raw_food_sales")

    final_df.to_sql(
        "raw_food_sales",
        conn,
        if_exists="append",
        index=False
    )

    conn.commit()
    conn.close()

    print("Walmart Kaggle data loaded successfully.")
    print("Rows inserted:", len(final_df))


if __name__ == "__main__":
    load_walmart_data()