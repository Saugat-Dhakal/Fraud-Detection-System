
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Remove exact duplicates
df = df.drop_duplicates()

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Calculate class weights using training data only
classes = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

print("\nClass Weight Results")

for class_label, weight in zip(classes, weights):
    print(f"Class {class_label}: {weight:.4f}")

print("\nTraining Class Distribution:")
print(y_train.value_counts())
