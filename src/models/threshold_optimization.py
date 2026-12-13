
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("data/raw/creditcard.csv")
df = df.drop_duplicates()

X = df.drop("Class", axis=1)
y = df["Class"]


# ============================================================
# 2. SPLIT DATA
# ============================================================

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.2,
    random_state=42,
    stratify=y_train_val
)


# ============================================================
# 3. TRAIN ORIGINAL RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest...")

model.fit(X_train, y_train)


# ============================================================
# 4. GET VALIDATION PROBABILITIES
# ============================================================

y_probability = model.predict_proba(X_val)[:, 1]


# ============================================================
# 5. TEST DIFFERENT THRESHOLDS
# ============================================================

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

results = []

for threshold in thresholds:

    y_pred = (y_probability >= threshold).astype(int)

    precision = precision_score(
        y_val, y_pred, zero_division=0
    )

    recall = recall_score(
        y_val, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred, zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(results_df.to_string(index=False))


# ============================================================
# 7. BEST THRESHOLD BASED ON F1-SCORE
# ============================================================

best_index = results_df["F1-Score"].idxmax()

best_threshold = results_df.loc[
    best_index, "Threshold"
]

print("\nBest Threshold:", best_threshold)

# Validation predictions at selected threshold
y_val_best = (y_probability >= best_threshold).astype(int)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_val_best))



from sklearn.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

# Evaluate the selected threshold on untouched test data
print("\n" + "=" * 55)
print("FINAL TEST EVALUATION - THRESHOLD 0.4")
print("=" * 55)

y_test_probability = model.predict_proba(X_test)[:, 1]

final_threshold = 0.4

y_test_pred = (
    y_test_probability >= final_threshold
).astype(int)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    zero_division=0
))

print("Precision:", precision_score(y_test, y_test_pred))
print("Recall:", recall_score(y_test, y_test_pred))
print("F1-Score:", f1_score(y_test, y_test_pred))

print(
    "PR-AUC:",
    average_precision_score(y_test, y_test_probability)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_test, y_test_probability)
)


import os
import joblib

# Create artifacts directory if it doesn't exist
os.makedirs("artifacts", exist_ok=True)

# Store model, threshold, and feature information together
model_artifact = {
    "model": model,
    "threshold": float(final_threshold),
    "feature_names": X.columns.tolist(),
    "model_name": "Random Forest"
}

# Save the artifact
joblib.dump(
    model_artifact,
    "artifacts/fraud_detection_model.joblib"
)

print("\nModel saved successfully!")
print("Location: artifacts/fraud_detection_model.joblib")
