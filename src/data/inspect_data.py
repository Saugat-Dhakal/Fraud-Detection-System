
import pandas as pd

DATA_PATH = "data/raw/creditcard.csv"

df = pd.read_csv(DATA_PATH)

# 1. First five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# 2. Last five records
print("\nLAST FIVE RECORDS")
print(df.tail())

# 3. Number of rows and columns
print("\nDATASET SHAPE")
print(df.shape)

# 4. Column names
print("\nCOLUMN NAMES")
print(df.columns)

# 5. Dataset information
print("\nDATASET INFORMATION")
df.info()

# 6. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

print(df["Class"].value_counts())

print(df["Class"].value_counts(normalize=True) * 100)

import matplotlib.pyplot as plt

class_counts = df["Class"].value_counts()

class_counts.plot(
    kind="bar",
    figsize=(8, 5),
    rot=0
)

plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

plt.xticks([0, 1], ["Legitimate", "Fraud"])

plt.show()