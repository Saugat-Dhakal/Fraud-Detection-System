
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 1. Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

# 2. Remove exact duplicates
df = df.drop_duplicates()

# 3. Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Scale Amount and Time
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)

X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)

# 6. Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# 7. Train model
model.fit(X_train, y_train)

# 8. Make predictions using different thresholds

y_probability = model.predict_proba(X_test)[:, 1]

thresholds = [0.3, 0.5, 0.7, 0.9]

for threshold in thresholds:

    y_pred_threshold = (
        y_probability >= threshold
    ).astype(int)

    print(f"\nResults for Threshold: {threshold}")



    print(
        classification_report(
            y_test,
            y_pred_threshold,
            zero_division=0
        )
    )
    # Final predictions using default threshold

    y_pred = (y_probability >= 0.5).astype(int)
    

# 9. Evaluate model
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 10. ROC-AUC score
y_probability = model.predict_proba(X_test)[:, 1]

print("ROC-AUC Score:", roc_auc_score(y_test, y_probability))
