
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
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
# 3. DEFINE RANDOM FOREST
# ============================================================

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=1
)


# ============================================================
# 4. DEFINE HYPERPARAMETER SEARCH SPACE
# ============================================================

param_grid = {
    "n_estimators": [100, 150],
    "max_depth": [8, 12, 16],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.5],
    "class_weight": [None, "balanced_subsample"]
}


# ============================================================
# 5. CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


# ============================================================
# 6. RANDOMIZED SEARCH
# ============================================================

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=6,
    scoring="average_precision",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=2
)

print("\nStarting Hyperparameter Tuning...")

random_search.fit(X_train, y_train)


# ============================================================
# 7. DISPLAY BEST PARAMETERS
# ============================================================

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest Cross-Validation PR-AUC:")
print(random_search.best_score_)


# ============================================================
# 8. VALIDATE BEST MODEL
# ============================================================

best_model = random_search.best_estimator_

y_val_probability = best_model.predict_proba(X_val)[:, 1]

y_val_pred = best_model.predict(X_val)

print("\nValidation Confusion Matrix:")
print(confusion_matrix(y_val, y_val_pred))

print("\nValidation Classification Report:")
print(
    classification_report(
        y_val,
        y_val_pred,
        zero_division=0
    )
)

print(
    "\nValidation PR-AUC:",
    average_precision_score(y_val, y_val_probability)
)

print(
    "Validation ROC-AUC:",
    roc_auc_score(y_val, y_val_probability)
)


# ============================================================
# 9. FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("TUNED RANDOM FOREST - FINAL TEST RESULTS")
print("=" * 60)

# Predict on untouched test data
y_test_pred = best_model.predict(X_test)

# Get fraud probabilities
y_test_probability = best_model.predict_proba(X_test)[:, 1]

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
    "\nTest PR-AUC:",
    average_precision_score(
        y_test,
        y_test_probability
    )
)

# ROC-AUC
print(
    "Test ROC-AUC:",
    roc_auc_score(
        y_test,
        y_test_probability
    )
)
