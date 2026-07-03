import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

data_path = Path(__file__).resolve().parent.parent / "data" / "Athlete_Performance_Cleaned_Dataset.xlsx"
df = pd.read_excel(data_path)

# 1. Dataset Shape
print("### 1. Dataset Shape")
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}\n")

# 2. Data Types
print("### 2. Data Types")
print(df.info())

# 3. Missing Values
print("\n### 3. Missing Values")
missing_values = df.isnull().sum()
missing_percentage = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing_values, 'Percentage': missing_percentage})
print(missing_df[missing_df['Missing Count'] > 0])

# 4. Duplicate Records
print("\n### 4. Duplicate Records")
duplicates = df.duplicated().sum()
print(f"Number of duplicate records: {duplicates}\n")

# 5. Statistical Summary
print("\n### 5. Statistical Summary (Numerical Features)")
print(df.describe())

print("\n### 5. Statistical Summary (Categorical Features)")
print(df.describe(include='object'))

# 6. Target Variable Analysis (Performance_Score)
print("\n### 6. Target Variable Analysis (Performance_Score)")
print(df['Performance_Score'].describe())
plt.figure(figsize=(10, 6))
sns.histplot(df['Performance_Score'], kde=True)
plt.title('Distribution of Performance Score')
plt.xlabel('Performance Score')
plt.ylabel('Frequency')
visualization_path = Path(__file__).resolve().parent.parent / "visualizations" / "performance_score_distribution.png"
plt.savefig(visualization_path)
plt.close()

# Convert Performance_Score to categories for classification demonstration
bins = [0, 33, 66, 100]
labels = ['Low', 'Medium', 'High']
df['Performance_Category'] = pd.cut(df['Performance_Score'], bins=bins, labels=labels, right=False)
print("\nPerformance Category Distribution:")
print(df['Performance_Category'].value_counts())

# 7. Feature Classification (Numerical and Categorical)
print("\n### 7. Feature Classification")
numerical_features = df.select_dtypes(include=np.number).columns.tolist()
categorical_features = df.select_dtypes(include='object').columns.tolist()

# Remove target variable from numerical features list if present
if 'Performance_Score' in numerical_features:
    numerical_features.remove('Performance_Score')
if 'Performance_Category' in categorical_features:
    categorical_features.remove('Performance_Category')

print(f"Numerical Features: {numerical_features}\n")
print(f"Categorical Features: {categorical_features}\n")
