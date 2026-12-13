
import joblib
import pandas as pd

# Load saved model artifact
artifact = joblib.load(
    "artifacts/fraud_detection_model.joblib"
)

model = artifact["model"]
threshold = artifact["threshold"]
feature_names = artifact["feature_names"]

print("Model loaded successfully!")
print("Selected threshold:", threshold)

# Load a transaction from the dataset for demonstration
df = pd.read_csv("data/raw/creditcard.csv")
df = df.drop_duplicates()

# Select one transaction (features only)
transaction = df.drop("Class", axis=1).iloc[[0]]

# Ensure feature order matches training
transaction = transaction[feature_names]

# Predict fraud probability
fraud_probability = model.predict_proba(transaction)[0][1]

# Apply selected threshold
prediction = int(fraud_probability >= threshold)

print("\nTransaction Prediction")
print("----------------------")
print("Fraud Probability:", round(fraud_probability, 4))
print("Prediction:", prediction)

if prediction == 1:
    print("Result: Potential Fraud")
else:
    print("Result: Likely Legitimate")
