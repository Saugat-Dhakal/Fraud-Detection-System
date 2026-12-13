
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("data/raw/creditcard.csv")

# Remove exact duplicate records

print("\nBefore Removing Duplicates:", df.shape)

df = df.drop_duplicates()

print("After Removing Duplicates:", df.shape)
print("Remaining Duplicates:", df.duplicated().sum())

print("Original Dataset Shape:", df.shape)


# ==========================================
# STEP 2: CHECK MISSING VALUES
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum().sum())


# ==========================================
# STEP 3: CHECK DUPLICATES
# ==========================================

print("\nDuplicate Records:")
print(df.duplicated().sum())

# We are not removing duplicates automatically.
# We will investigate them before making a decision.


# ==========================================
# STEP 4: SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop("Class", axis=1)

y = df["Class"]


# ==========================================
# STEP 5: TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Duplicate overlap investigation

row_hashes = pd.util.hash_pandas_object(df, index=False)

train_hashes = set(row_hashes.loc[X_train.index])
test_hashes = row_hashes.loc[X_test.index]

overlap_count = test_hashes.isin(train_hashes).sum()

print("\nDuplicate Overlap Investigation")
print("Test records matching training records:", overlap_count)




# ==========================================
# STEP 6: FEATURE SCALING
# ==========================================

scaler = StandardScaler()

# Fit only on training data
X_train[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)

# Transform testing data using training parameters
X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)


# Apply SMOTE to training data only

smote = SMOTE(
    sampling_strategy=0.2,
    random_state=42
)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

print("\nTraining Shape Before SMOTE:", X_train.shape)
print("Training Shape After SMOTE:", X_train_smote.shape)

print("\nTesting Shape:", X_test.shape)
print("Testing Fraud Distribution:")
print(y_test.value_counts())



# ==========================================
# STEP 7: DISPLAY RESULTS
# ==========================================

print("\nTraining Dataset Shape:", X_train.shape)

print("Testing Dataset Shape:", X_test.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())

print("\nTraining Data After Scaling:")
print(X_train[["Amount", "Time"]].head())

print("\nPreprocessing Completed!")


# ==========================================
# STEP 5.1: CHECK DUPLICATE OVERLAP
# ==========================================

# Generate a hash for each original transaction
row_hashes = pd.util.hash_pandas_object(
    df,
    index=False
)

# Hashes belonging to training and testing data
train_hashes = set(row_hashes.loc[X_train.index])

test_hashes = row_hashes.loc[X_test.index]

# Count test records also present in training data
overlap_count = test_hashes.isin(train_hashes).sum()

print("\nDuplicate Overlap Investigation")
print("Test records matching training records:", overlap_count)
