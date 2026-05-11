import random
from datetime import datetime
from database import get_connection, init_db

PRODUCTS = [
    ("Banana", "Fruit", 2.5),
    ("Apple", "Fruit", 3.0),
    ("Milk", "Dairy", 12.0),
    ("Yogurt", "Dairy", 8.0),
    ("Bread", "Bakery", 4.0),
    ("Chicken", "Meat", 35.0),
    ("Salad", "Vegetable", 10.0),
    ("Tomato", "Vegetable", 5.0),
]


def generate_food_sales_record():
    product_name, category, unit_price = random.choice(PRODUCTS)

    today = datetime.now()
    day_of_week = today.weekday()
    is_weekend = 1 if day_of_week in [5, 6] else 0
    is_holiday = random.choice([0, 0, 0, 1])
    promotion = random.choice([0, 0, 1])
    temperature = round(random.uniform(2, 28), 1)
    current_stock = random.randint(20, 250)
    expiry_days = random.randint(1, 14)

    base_demand = {
        "Fruit": 45,
        "Dairy": 35,
        "Bakery": 40,
        "Meat": 25,
        "Vegetable": 38
    }.get(category, 30)

    demand = base_demand

    if promotion:
        demand += random.randint(10, 30)

    if is_weekend:
        demand += random.randint(5, 20)

    if is_holiday:
        demand += random.randint(5, 25)

    if temperature > 20 and category in ["Fruit", "Vegetable"]:
        demand += random.randint(5, 20)

    demand += random.randint(-10, 10)
    units_sold = max(0, min(current_stock, demand))

    overstock = max(0, current_stock - units_sold)
    expiry_factor = max(1, 8 - expiry_days)

    waste_quantity = int(overstock * expiry_factor / 10)
    waste_quantity = min(waste_quantity, overstock)

    return {
        "product_name": product_name,
        "category": category,
        "store_id": random.randint(1, 5),
        "date": today.strftime("%Y-%m-%d"),
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "promotion": promotion,
        "temperature": temperature,
        "current_stock": current_stock,
        "units_sold": units_sold,
        "unit_price": unit_price,
        "expiry_days": expiry_days,
        "waste_quantity": waste_quantity,
        "source": "simulated_live_system",
        "created_at": datetime.now().isoformat()
    }


def insert_food_sales_record(record):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO raw_food_sales (
        product_name, category, store_id, date, day_of_week,
        is_weekend, is_holiday, promotion, temperature,
        current_stock, units_sold, unit_price, expiry_days,
        waste_quantity, source, created_at
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record["product_name"],
        record["category"],
        record["store_id"],
        record["date"],
        record["day_of_week"],
        record["is_weekend"],
        record["is_holiday"],
        record["promotion"],
        record["temperature"],
        record["current_stock"],
        record["units_sold"],
        record["unit_price"],
        record["expiry_days"],
        record["waste_quantity"],
        record["source"],
        record["created_at"]
    ))

    conn.commit()
    conn.close()


def ingest_live_records(n=100):
    for _ in range(n):
        record = generate_food_sales_record()
        insert_food_sales_record(record)

    print(f"{n} food sales records inserted successfully.")


if __name__ == "__main__":
    ingest_live_records(500)
