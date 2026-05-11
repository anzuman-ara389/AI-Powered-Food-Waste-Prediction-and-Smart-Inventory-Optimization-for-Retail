import requests
from live_ingestion import generate_food_sales_record

API_URL = "http://127.0.0.1:8000/sales-event"


def send_sales_event():
    record = generate_food_sales_record()
    response = requests.post(API_URL, json=record)

    print("Status code:", response.status_code)
    print("Response:", response.json())


if __name__ == "__main__":
    send_sales_event()
