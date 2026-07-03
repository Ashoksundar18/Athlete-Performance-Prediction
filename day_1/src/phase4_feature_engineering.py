import pandas as pd
from pathlib import Path

# ==========================================
# Project Paths
# ==========================================

project_root = Path(__file__).resolve().parent.parent

data_dir = project_root / "data"

data_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# Load Dataset
# ==========================================

data_path = data_dir / "Athlete_Performance_Cleaned_Dataset.xlsx"

df = pd.read_excel(data_path)

# Remove duplicate records
df.drop_duplicates(inplace=True)

print("### Phase 4: Feature Engineering")

# ==========================================
# Feature Engineering
# ==========================================

# Training Load
df["Training_Load"] = (
    df["Training_Hours"] *
    df["Calories_Burned"]
)

# Recovery Efficiency
df["Recovery_Efficiency"] = (
    df["Recovery_Score"] /
    df["Sleep_Hours"]
)

# Calories per Training Hour
df["Calories_per_Hour"] = (
    df["Calories_Burned"] /
    df["Training_Hours"]
)

# Speed per Distance
df["Speed_per_Distance"] = (
    df["Speed"] /
    df["Distance"]
)

# Performance Improvement
df["Performance_Improvement"] = (
    df["Performance_Score"] -
    df["Previous_Performance"]
)

print(
    "\nNew Features Created:"
)

print("- Training_Load")
print("- Recovery_Efficiency")
print("- Calories_per_Hour")
print("- Speed_per_Distance")
print("- Performance_Improvement")

# ==========================================
# Correlation Analysis
# ==========================================

print("\n### Correlation with Performance Score")

new_features = [
    "Training_Load",
    "Recovery_Efficiency",
    "Calories_per_Hour",
    "Speed_per_Distance",
    "Performance_Improvement"
]

correlation = (
    df[new_features + ["Performance_Score"]]
    .corr()["Performance_Score"]
    .sort_values(ascending=False)
)

print(correlation)

# ==========================================
# Save Dataset
# ==========================================

output_path = data_dir / "Athlete_Performance_with_Features.csv"

df.to_csv(
    output_path,
    index=False
)

print("\n===================================")
print("Feature Engineering Completed")
print("===================================")

print(f"\nDataset saved successfully to:\n{output_path}")

print(f"\nFinal Dataset Shape: {df.shape}")

print(f"Total Features: {len(df.columns)}")