
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict, model_validator
import joblib
import pandas as pd
import logging
import math


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Initialize FastAPI
app = FastAPI(
    title="Fraud Detection API",
    description="Credit Card Fraud Detection using Random Forest",
    version="1.0.0"
)


# Load saved model
artifact = joblib.load(
    "artifacts/fraud_detection_model.joblib"
)

model = artifact["model"]
threshold = artifact["threshold"]
feature_names = artifact["feature_names"]


# Define input validation schema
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


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to Fraud Detection API",
        "status": "Running"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# Fraud prediction endpoint
@app.post("/predict")
def predict_fraud(transaction: Transaction):

    try:
        # Convert validated input into a DataFrame
        transaction_data = pd.DataFrame(
            [transaction.model_dump()]
        )

        # Ensure feature order matches model training
        transaction_data = transaction_data[feature_names]

        # Generate fraud score
        probability = model.predict_proba(
            transaction_data
        )[0][1]

        # Apply selected threshold
        prediction = int(probability >= threshold)

        logger.info(
            "Prediction completed: fraud_probability=%.4f",
            probability
        )

        return {
            "fraud_probability": round(float(probability), 4),
            "threshold": float(threshold),
            "prediction": prediction,
            "result": (
                "Potential Fraud"
                if prediction == 1
                else "Likely Legitimate"
            )
        }

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process transaction prediction"
        )
