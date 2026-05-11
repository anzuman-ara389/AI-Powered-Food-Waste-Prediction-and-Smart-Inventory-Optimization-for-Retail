from drift_detection import run_drift_check
from preprocess import preprocess_data
from train import train_model


def auto_retrain():
    drift_result = run_drift_check()

    if drift_result.get("drift_detected"):
        print("Drift detected. Running preprocessing and retraining.")
        preprocess_data()
        metrics = train_model()
        return {
            "status": "retrained",
            "reason": "drift_detected",
            "metrics": metrics
        }

    print("No drift detected. Retraining skipped.")
    return {
        "status": "skipped",
        "reason": "no_drift_detected"
    }


if __name__ == "__main__":
    print(auto_retrain())
