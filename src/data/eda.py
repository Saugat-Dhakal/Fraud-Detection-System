
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load original dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Display dataset shape
print("Dataset Shape:", df.shape)

# Count each class
print("\nClass Distribution:")
print(df["Class"].value_counts())

# Calculate percentages
print("\nClass Percentages:")
print(df["Class"].value_counts(normalize=True) * 100)

# Visualize class distribution
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Class")

plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")
plt.xticks([0, 1], ["Legitimate", "Fraud"])

plt.show()


print("\nTRANSACTION AMOUNT ANALYSIS")

print("Mean:", df["Amount"].mean())
print("Median:", df["Amount"].median())
print("Minimum:", df["Amount"].min())
print("Maximum:", df["Amount"].max())
print("Standard Deviation:", df["Amount"].std())



# Transaction Amount Histogram (Zoomed View)

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="Amount",
    bins=50
)

plt.xscale("log")

plt.title("Transaction Amount Distribution (Log Scale)")
plt.xlabel("Transaction Amount (Log Scale)")
plt.ylabel("Frequency")

plt.show()


plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount"
)

plt.title("Transaction Amount by Class")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.show()

#Investigation 3: Transaction Time Analysis

df["Hour"] = df["Time"] / 3600

#Visualize transaction timing

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="Hour",
    bins=48
)

plt.title("Transaction Distribution Over Time")
plt.xlabel("Elapsed Hours")
plt.ylabel("Number of Transactions")

plt.show()

#Compare fraud and legitimate transactions over time

plt.figure(figsize=(12, 5))

sns.histplot(
    data=df,
    x="Hour",
    hue="Class",
    bins=48,
    element="step",
    stat="density",
    common_norm=False
)

plt.title("Transaction Time Distribution by Class")
plt.xlabel("Elapsed Hours")
plt.ylabel("Density")

plt.show()

#comparing few features

features = ["V1", "V2", "V3", "V4"]

plt.figure(figsize=(12, 8))

for i, feature in enumerate(features):

    plt.subplot(2, 2, i + 1)

    sns.histplot(
        data=df,
        x=feature,
        hue="Class",
        bins=50,
        element="step",
        stat="density",
        common_norm=False
    )

    plt.title(f"Distribution of {feature}")

plt.tight_layout()
plt.show()

# Investigation 5: Correlation Analysis

correlation = df.corr(numeric_only=True)

print(correlation)

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False,
    linewidths=0.2
)

plt.title("Feature Correlation Heatmap")

plt.show()

#Finding features most correlated with fraud

class_corr = correlation["Class"].drop("Class")

class_corr = class_corr.sort_values(
    ascending=False
)

print("Features positively correlated with fraud:")
print(class_corr.head(10))

print("\nFeatures negatively correlated with fraud:")
print(class_corr.tail(10))

#Investigation 6: Outlier Analysis

Q1 = df["Amount"].quantile(0.25)

Q3 = df["Amount"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR

upper_bound = Q3 + 1.5 * IQR

outliers = df[
    (df["Amount"] < lower_bound) |
    (df["Amount"] > upper_bound)
]

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)

print("Potential Outliers:", len(outliers))
