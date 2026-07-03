import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# Project Paths
# ==========================================

project_root = Path(__file__).resolve().parent.parent

data_dir = project_root / "data"
visualization_dir = project_root / "visualizations"

visualization_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# Load Dataset
# ==========================================

data_path = data_dir / "Athlete_Performance_Cleaned_Dataset.xlsx"

df = pd.read_excel(data_path)

# Remove duplicates
df.drop_duplicates(inplace=True)

# ==========================================
# Numerical Features
# ==========================================

numerical_features = [
    "Age",
    "Training_Hours",
    "Sleep_Hours",
    "Calories_Burned",
    "Heart_Rate",
    "Recovery_Score",
    "Speed",
    "Distance",
    "Previous_Performance",
    "Performance_Score"
]

# ==========================================
# 1. Histograms
# ==========================================

print("### 1. Histograms")

df[numerical_features].hist(
    figsize=(15, 12),
    bins=20
)

plt.suptitle("Histograms of Numerical Features")

plt.savefig(
    visualization_dir / "histograms.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 2. Box Plots
# ==========================================

print("### 2. Box Plots")

plt.figure(figsize=(15,8))

sns.boxplot(data=df[numerical_features])

plt.xticks(rotation=45)

plt.title("Box Plots of Numerical Features")

plt.savefig(
    visualization_dir / "boxplots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 3. Correlation Heatmap
# ==========================================

print("### 3. Correlation Heatmap")

plt.figure(figsize=(12,10))

correlation_matrix = df[numerical_features].corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.savefig(
    visualization_dir / "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 4. Count Plots
# ==========================================

print("### 4. Count Plots")

categorical_features = [
    "Gender",
    "Sport",
    "Injury_History"
]

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18,6)
)

for i, column in enumerate(categorical_features):

    sns.countplot(
        x=column,
        data=df,
        ax=axes[i]
    )

    axes[i].set_title(f"{column}")

plt.tight_layout()

plt.savefig(
    visualization_dir / "countplots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 5. Target vs Categorical
# ==========================================

print("### 5. Performance Score vs Categories")

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15,6)
)

sns.boxplot(
    x="Sport",
    y="Performance_Score",
    data=df,
    ax=axes[0]
)

axes[0].set_title("Performance Score by Sport")

sns.boxplot(
    x="Gender",
    y="Performance_Score",
    data=df,
    ax=axes[1]
)

axes[1].set_title("Performance Score by Gender")

plt.tight_layout()

plt.savefig(
    visualization_dir / "target_vs_categorical.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# Completed
# ==========================================

print("\nEDA Completed Successfully.")
print(f"Visualizations saved in:\n{visualization_dir}")