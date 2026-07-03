import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

# ==========================================
# Project Paths
# ==========================================

project_root = Path(__file__).resolve().parent.parent

data_dir = project_root / "data"
models_dir = project_root / "models"
visualization_dir = project_root / "visualizations"

models_dir.mkdir(parents=True, exist_ok=True)
visualization_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# Load Processed Data
# ==========================================

X_train = pd.read_csv(data_dir / "X_train_processed.csv")
X_test = pd.read_csv(data_dir / "X_test_processed.csv")

y_train = pd.read_csv(data_dir / "y_train.csv").values.ravel()
y_test = pd.read_csv(data_dir / "y_test.csv").values.ravel()

# ==========================================
# Phase 5 : Model Selection
# ==========================================

print("### Phase 5 : Model Selection")

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(random_state=42),

    "Random Forest": RandomForestRegressor(random_state=42),

    "Gradient Boosting": GradientBoostingRegressor(random_state=42),

    "XGBoost": XGBRegressor(
        random_state=42,
        objective="reg:squarederror"
    )

}

results = []

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )

    results.append({

        "Model": name,

        "CV R2 Mean": scores.mean(),

        "CV R2 Std": scores.std()

    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV R2 Mean",
    ascending=False
)

print(results_df)

# ==========================================
# Phase 6 : Hyperparameter Tuning
# ==========================================

print("\n### Phase 6 : Hyperparameter Tuning")

param_grid = {

    "n_estimators": [50,100],

    "max_depth":[None,10,20],

    "min_samples_split":[2,5]

}

grid_search = GridSearchCV(

    RandomForestRegressor(random_state=42),

    param_grid,

    cv=3,

    scoring="r2",

    n_jobs=-1

)

grid_search.fit(X_train,y_train)

best_model = grid_search.best_estimator_

print("\nBest Parameters")

print(grid_search.best_params_)

print(f"Best CV R2 : {grid_search.best_score_:.4f}")

# ==========================================
# Phase 7 : Evaluation
# ==========================================

print("\n### Phase 7 : Model Evaluation")

y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test,y_pred)

mse = mean_squared_error(y_test,y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test,y_pred)

print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

# ==========================================
# Phase 8 : Feature Importance
# ==========================================

print("\n### Phase 8 : Feature Importance")

feature_importance = pd.DataFrame({

    "Feature":X_train.columns,

    "Importance":best_model.feature_importances_

})

feature_importance = feature_importance.sort_values(

    by="Importance",

    ascending=False

)

plt.figure(figsize=(12,8))

sns.barplot(

    data=feature_importance.head(15),

    x="Importance",

    y="Feature"

)

plt.title("Top 15 Feature Importance")

plt.tight_layout()

plt.savefig(

    visualization_dir / "feature_importance.png",

    dpi=300

)

plt.close()

print("\nTop 10 Important Features")

print(feature_importance.head(10))

# ==========================================
# Save Model
# ==========================================

model_path = models_dir / "best_model.joblib"

joblib.dump(

    best_model,

    model_path

)

print("\n=====================================")
print("Machine Learning Completed")
print("=====================================")

print(f"\nModel saved to:\n{model_path}")

print(f"\nFeature importance chart saved to:\n{visualization_dir}")