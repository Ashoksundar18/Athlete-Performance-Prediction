import pandas as pd
import json

# Load the dataset with new features
df = pd.read_csv("/home/ubuntu/data/Athlete_Performance_with_Features.csv")

# 1. KPI Data
kpis = {
    "Total Athletes": int(df['Athlete_ID'].nunique()),
    "Avg Performance": round(float(df['Performance_Score'].mean()), 2),
    "Avg Training Hours": round(float(df['Training_Hours'].mean()), 2),
    "Injury Rate": round(float(df['Injury_History'].mean() * 100), 2)
}

# 2. Performance by Sport
sport_performance = df.groupby('Sport')['Performance_Score'].mean().reset_index().to_dict(orient='records')

# 3. Recovery vs Performance (Sample for scatter plot)
recovery_performance = df.sample(200)[['Recovery_Score', 'Performance_Score']].to_dict(orient='records')

# 4. Feature Importance (from Phase 8 results)
feature_importance = [
    {"Feature": "Calories_Burned", "Importance": 0.36},
    {"Feature": "Previous_Performance", "Importance": 0.19},
    {"Feature": "Recovery_Score", "Importance": 0.09},
    {"Feature": "Training_Hours", "Importance": 0.07},
    {"Feature": "Injury_History", "Importance": 0.05}
]

# Combine all data
dashboard_data = {
    "kpis": kpis,
    "sport_performance": sport_performance,
    "recovery_performance": recovery_performance,
    "feature_importance": feature_importance
}

# Save to JSON
with open('/home/ubuntu/dashboard/dashboard_data.json', 'w') as f:
    json.dump(dashboard_data, f)

print("Dashboard data saved to /home/ubuntu/dashboard/dashboard_data.json")
