
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

# 1. Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

# 2. Remove exact duplicates
df = df.drop_duplicates()

# 3. Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# 4. Create training and testing datasets
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.2,
    random_state=42,
    stratify=y_train_val
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# 6. Create two Random Forest models
models = {
    "Random Forest - Without Class Weight":
        RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

    "Random Forest - With Class Weight":
        RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
}

# 7. Train and evaluate both models
for name, model in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    # Train model
    model.fit(X_train, y_train)

    # Predict validation data
    y_pred = model.predict(X_val)

    # Predict fraud probabilities
    y_probability = model.predict_proba(X_val)[:, 1]

    # Confusion matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_val,
        y_pred,
        zero_division=0
    ))

    # PR-AUC
    print(
        "PR-AUC:",
        average_precision_score(y_val, y_probability)
    )

    # ROC-AUC
    print(
        "ROC-AUC:",
        roc_auc_score(y_val, y_probability)
    )


# ============================================================
# FINAL EVALUATION ON UNTOUCHED TEST DATA
# ============================================================

print("\n\nFINAL TEST EVALUATION")

for name, model in models.items():

    print("\n" + "=" * 60)
    print(name, "- TEST RESULTS")
    print("=" * 60)

    # Predict on test dataset
    y_test_pred = model.predict(X_test)

    # Get fraud probabilities
    y_test_probability = model.predict_proba(X_test)[:, 1]

    # Confusion Matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))

    # Classification Report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_test_pred,
            zero_division=0
        )
    )

    # PR-AUC
    print(
        "PR-AUC:",
        average_precision_score(
            y_test,
            y_test_probability
        )
    )

    # ROC-AUC
    print(
        "ROC-AUC:",
        roc_auc_score(
            y_test,
            y_test_probability
        )
    )
