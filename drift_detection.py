import pandas as pd
from datetime import datetime
from database import get_connection, init_db


DRIFT_FEATURES = [
    "units_sold",
    "current_stock",
    "temperature",
    "waste_quantity"
]


def run_drift_check(threshold=0.25):
    init_db()
    conn = get_connection()

    df = pd.read_sql_query("SELECT * FROM raw_food_sales", conn)

    if len(df) < 50:
        conn.close()
        return {
            "message": "Not enough data for drift detection.",
            "drift_detected": False
        }

    reference = df.iloc[: int(len(df) * 0.7)]
    current = df.iloc[int(len(df) * 0.7):]

    drift_detected_any = False
    reports = []

    cursor = conn.cursor()

    for feature in DRIFT_FEATURES:
        reference_mean = float(reference[feature].mean())
        current_mean = float(current[feature].mean())

        if reference_mean == 0:
            drift_score = 0
        else:
            drift_score = abs(current_mean - reference_mean) / abs(reference_mean)

        drift_detected = int(drift_score > threshold)

        if drift_detected:
            drift_detected_any = True

        cursor.execute("""
        INSERT INTO drift_reports (
            feature_name, reference_mean, current_mean,
            drift_score, drift_detected, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """, (
            feature,
            reference_mean,
            current_mean,
            float(drift_score),
            drift_detected,
            datetime.now().isoformat()
        ))

        reports.append({
            "feature": feature,
            "reference_mean": reference_mean,
            "current_mean": current_mean,
            "drift_score": drift_score,
            "drift_detected": bool(drift_detected)
        })

    conn.commit()
    conn.close()

    return {
        "drift_detected": drift_detected_any,
        "reports": reports
    }


if __name__ == "__main__":
    result = run_drift_check()
    print(result)
