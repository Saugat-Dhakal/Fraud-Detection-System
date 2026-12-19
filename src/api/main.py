
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict, model_validator
import joblib
import pandas as pd
import logging
import math


# ============================================================
# 1. CONFIGURATION
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Fraud Detection API",
    description="Credit Card Fraud Detection using Random Forest",
    version="2.0.0"
)

# Load trained model
artifact = joblib.load(
    "artifacts/fraud_detection_model.joblib"
)

model = artifact["model"]
threshold = float(artifact["threshold"])
feature_names = artifact["feature_names"]


# ============================================================
# 2. INPUT VALIDATION
# ============================================================

class Transaction(BaseModel):

    model_config = ConfigDict(extra="forbid")

    Time: float = Field(ge=0)

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    Amount: float = Field(ge=0)

    @model_validator(mode="after")
    def check_finite_values(self):
        for key, value in self.model_dump().items():
            if not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        return self


# ============================================================
# 3. HELPER FUNCTION
# ============================================================

def predict_transactions(transactions):

    transaction_data = pd.DataFrame(
        [transaction.model_dump() for transaction in transactions]
    )

    # Match the exact feature order used during training
    transaction_data = transaction_data[feature_names]

    scores = model.predict_proba(transaction_data)[:, 1]

    predictions = (scores >= threshold).astype(int)

    results = []

    for index, (score, prediction) in enumerate(
        zip(scores, predictions)
    ):
        results.append({
            "row_number": index + 1,
            "fraud_probability": round(float(score), 6),
            "threshold": threshold,
            "prediction": int(prediction),
            "result": (
                "Potential Fraud"
                if prediction == 1
                else "Likely Legitimate"
            )
        })

    return results


# ============================================================
# 4. HOME AND HEALTH ENDPOINTS
# ============================================================

@app.get("/")
def home():
    return {
        "message": "Welcome to Fraud Detection API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_name": artifact.get("model_name", "Random Forest"),
        "threshold": threshold
    }


# ============================================================
# 5. SINGLE TRANSACTION PREDICTION
# ============================================================

@app.post("/predict")
def predict_fraud(transaction: Transaction):

    try:
        results = predict_transactions([transaction])
        result = results[0]

        logger.info("Single transaction prediction completed")

        return {
            "fraud_probability": result["fraud_probability"],
            "threshold": result["threshold"],
            "prediction": result["prediction"],
            "result": result["result"]
        }

    except Exception:
        logger.exception("Single prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process transaction prediction"
        )


# ============================================================
# 6. BATCH TRANSACTION PREDICTION
# ============================================================

@app.post("/predict-batch")
def predict_batch(transactions: list[Transaction]):

    try:

        if not transactions:
            raise HTTPException(
                status_code=400,
                detail="No transactions provided"
            )

        if len(transactions) > 5000:
            raise HTTPException(
                status_code=400,
                detail="Maximum 5000 transactions per request"
            )

        results = predict_transactions(transactions)

        fraud_count = sum(
            item["prediction"] == 1 for item in results
        )

        legitimate_count = len(results) - fraud_count

        logger.info(
            "Batch prediction completed: %s transactions",
            len(results)
        )

        return {
            "total_transactions": len(results),
            "fraud_count": fraud_count,
            "legitimate_count": legitimate_count,
            "threshold": threshold,
            "predictions": results
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Batch prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process batch prediction"
        )
