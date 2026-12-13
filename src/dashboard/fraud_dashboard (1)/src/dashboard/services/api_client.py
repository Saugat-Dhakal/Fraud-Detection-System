"""All HTTP communication with the existing FastAPI backend lives here."""
import requests

API_URL = "http://127.0.0.1:8001"
TIMEOUT = 5
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def health():
    """Return (ok, payload_or_error)."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=TIMEOUT)
        r.raise_for_status()
        return True, r.json()
    except Exception as e:
        return False, str(e)


def predict(values: dict):
    """POST to /predict. Returns (result_dict, error). Response keys are normalised
    because the exact schema should be confirmed against src/api/main.py."""
    try:
        r = requests.post(f"{API_URL}/predict", json=values, timeout=TIMEOUT)
        if r.status_code == 422:
            return None, f"Backend rejected the input: {r.json().get('detail')}"
        r.raise_for_status()
        d = r.json()
    except requests.ConnectionError:
        return None, f"Cannot reach the API at {API_URL}. Start FastAPI first."
    except Exception as e:
        return None, f"Prediction failed: {e}"
    score = next((d[k] for k in ("fraud_probability", "probability", "fraud_score", "score") if k in d), None)
    thr = d.get("threshold")
    pred = next((d[k] for k in ("is_fraud", "prediction", "predicted_class", "label") if k in d), None)
    if isinstance(pred, str):
        pred = pred.lower() in ("1", "fraud", "potential fraud", "true")
    if pred is None and score is not None and thr is not None:
        pred = score >= thr
    return {"score": score, "threshold": thr, "is_fraud": bool(pred), "raw": d}, None
