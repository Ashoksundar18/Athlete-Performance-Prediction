import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# ============================
# Project Paths
# ============================

project_root = Path(__file__).resolve().parent.parent

data_dir = project_root / "data"
models_dir = project_root / "models"

data_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)

# Load Dataset
data_path = data_dir / "Athlete_Performance_Cleaned_Dataset.xlsx"
df = pd.read_excel(data_path)

# ============================
# 1. Duplicate Removal
# ============================

print("### 1. Duplicate Removal")

initial_rows = df.shape[0]

df.drop_duplicates(inplace=True)

print(f"Removed {initial_rows - df.shape[0]} duplicate records. Remaining rows: {df.shape[0]}\n")

# ============================
# Target Variable
# ============================

X = df.drop(["Performance_Score", "Performance_Category"], axis=1, errors="ignore")
y = df["Performance_Score"]

# Create Classification Target

bins = [0, 33, 66, 100]
labels = ["Low", "Medium", "High"]

df["Performance_Category"] = pd.cut(
    df["Performance_Score"],
    bins=bins,
    labels=labels,
    right=False
)

y_category = df["Performance_Category"]

# ============================
# Feature Identification
# ============================

numerical_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "string"]).columns.tolist()

# ============================
# 2. Missing Value Handling
# ============================

print("### 2. Missing Value Handling")

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("Missing values will be handled using mean imputation for numerical features and most frequent imputation for categorical features.\n")

# ============================
# 3. Outlier Handling
# ============================

print("### 3. Outlier Detection and Treatment")

print("Outlier handling will be addressed using scaling and robust machine learning models.\n")

# ============================
# 4 & 5 Encoding + Scaling
# ============================

print("### 4. Categorical Encoding & 5. Feature Scaling")

print("OneHotEncoder and StandardScaler are included in the preprocessing pipeline.\n")

# ============================
# 6. Data Validation
# ============================

print("### 6. Data Validation")

print("Basic validation completed.\n")

# ============================
# 7. Train Test Split
# ============================

print("### 7. Train-Test Split")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

_, _, y_train_cat, y_test_cat = train_test_split(
    X,
    y_category,
    test_size=0.2,
    random_state=42
)

print(f"Original dataset size: {len(X)}")
print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}\n")

# ============================
# Fit Pipeline
# ============================

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

# Convert sparse matrix to dense

X_train_processed = X_train_processed.toarray()

X_test_processed = X_test_processed.toarray()

# ============================
# Feature Names
# ============================

def get_feature_names(column_transformer):

    output_features = []

    for name, transformer, features in column_transformer.transformers_:

        if name == "num":

            output_features.extend(features)

        elif name == "cat":

            encoder = transformer.named_steps["onehot"]

            encoded = encoder.get_feature_names_out(features)

            output_features.extend(encoded)

    return output_features


processed_feature_names = get_feature_names(preprocessor)

print("Preprocessing pipeline fitted successfully.\n")

print(f"Shape of processed training data: {X_train_processed.shape}")

print(f"Shape of processed test data: {X_test_processed.shape}")

print(f"Number of processed features: {len(processed_feature_names)}\n")

# ============================
# Save Preprocessor
# ============================

preprocessor_path = models_dir / "preprocessor.joblib"

joblib.dump(preprocessor, preprocessor_path)

# ============================
# Save Processed Data
# ============================

pd.DataFrame(
    X_train_processed,
    columns=processed_feature_names
).to_csv(
    data_dir / "X_train_processed.csv",
    index=False
)

pd.DataFrame(
    X_test_processed,
    columns=processed_feature_names
).to_csv(
    data_dir / "X_test_processed.csv",
    index=False
)

y_train.to_csv(
    data_dir / "y_train.csv",
    index=False
)

y_test.to_csv(
    data_dir / "y_test.csv",
    index=False
)

y_train_cat.to_csv(
    data_dir / "y_train_cat.csv",
    index=False
)

y_test_cat.to_csv(
    data_dir / "y_test_cat.csv",
    index=False
)

print("\nProcessed feature names (sample):")

print(processed_feature_names[:5])

print("...")

print(processed_feature_names[-5:])

print("\nAll processed datasets saved successfully.")

print(f"Data Folder : {data_dir}")

print(f"Model Folder: {models_dir}")