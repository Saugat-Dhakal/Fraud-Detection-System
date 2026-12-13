
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("data/raw/creditcard.csv")

df = df.drop_duplicates()

X = df.drop("Class", axis=1)
y = df["Class"]


# ============================================================
# 2. TRAIN / VALIDATION / TEST SPLIT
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

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# ============================================================
# 3. SCALE FEATURES FOR LOGISTIC REGRESSION
# ============================================================

X_train_lr = X_train.copy()
X_val_lr = X_val.copy()

scaler = StandardScaler()

X_train_lr[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_val_lr[["Time", "Amount"]] = scaler.transform(
    X_val[["Time", "Amount"]]
)


# ============================================================
# 4. DEFINE MODELS
# ============================================================

models = {

    "Logistic Regression": (
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),
        X_train_lr,
        X_val_lr
    ),

    "Random Forest - Without Weights": (
        RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        X_train,
        X_val
    ),

    "Random Forest - With Weights": (
        RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),
        X_train,
        X_val
    )
}


# ============================================================
# 5. TRAIN AND EVALUATE
# ============================================================

results = []

for name, (model, train_data, val_data) in models.items():

    print("\nTraining:", name)

    model.fit(train_data, y_train)

    y_probability = model.predict_proba(val_data)[:, 1]

    y_pred = model.predict(val_data)

    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)

    pr_auc = average_precision_score(y_val, y_probability)
    roc_auc = roc_auc_score(y_val, y_probability)

    results.append({
        "Model": name,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc
    })


# ============================================================
# 6. DISPLAY COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("MODEL COMPARISON - VALIDATION RESULTS")
print("=" * 70)

print(results_df.to_string(index=False))
