import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

from sklearn.model_selection import (
    cross_val_score,
    RandomizedSearchCV
)

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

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

print("===================================")
print("PHASE 5 : MODEL COMPARISON")
print("===================================")

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree":
        DecisionTreeRegressor(
            random_state=42
        ),

    "Random Forest":
        RandomForestRegressor(
            random_state=42
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(
            random_state=42
        ),

    "XGBoost":
        XGBRegressor(
            random_state=42,
            verbosity=0,
            objective="reg:squarederror"
        ),

    "LightGBM":
        LGBMRegressor(
            random_state=42,
            verbose=-1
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
# Phase 6 : Randomized Search
# ==========================================

print("\n===================================")
print("PHASE 6 : RANDOMIZED SEARCH")
print("===================================")

param_dist = {

    "n_estimators":[50,100,150,200],

    "max_depth":[5,10,15,None],

    "min_samples_split":[2,5,10],

    "min_samples_leaf":[1,2,4]

}

random_search = RandomizedSearchCV(

    estimator=RandomForestRegressor(

        random_state=42

    ),

    param_distributions=param_dist,

    n_iter=10,

    cv=3,

    scoring="r2",

    random_state=42,

    n_jobs=-1

)

random_search.fit(

    X_train,

    y_train

)

best_model = random_search.best_estimator_

print("\nRandom Search Best Parameters")

print(random_search.best_params_)

print(

    f"Best CV R2 : {random_search.best_score_:.4f}"

)

# ==========================================
# Phase 7 : Model Evaluation
# ==========================================

print("\n===================================")
print("PHASE 7 : MODEL EVALUATION")
print("===================================")

y_pred = best_model.predict(X_test)

mae = mean_absolute_error(

    y_test,

    y_pred

)

mse = mean_squared_error(

    y_test,

    y_pred

)

rmse = np.sqrt(mse)

r2 = r2_score(

    y_test,

    y_pred

)

print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

# ==========================================
# Phase 8 : Feature Importance
# ==========================================

print("\n===================================")
print("PHASE 8 : FEATURE IMPORTANCE")
print("===================================")

feature_importance = pd.DataFrame({

    "Feature": X_train.columns,

    "Importance": best_model.feature_importances_

})

feature_importance = feature_importance.sort_values(

    by="Importance",

    ascending=False

)

print("\nTop 10 Important Features\n")

print(feature_importance.head(10))

plt.figure(figsize=(12,8))

sns.barplot(

    data=feature_importance.head(15),

    x="Importance",

    y="Feature"

)

plt.title(

    "Top 15 Important Features"

)

plt.tight_layout()

plt.savefig(

    visualization_dir /

    "feature_importance_randomsearch.png",

    dpi=300

)

plt.close()

# ==========================================
# Save Model
# ==========================================

model_path = models_dir / "best_model_randomsearch.joblib"

joblib.dump(

    best_model,

    model_path

)

print("\n===================================")
print("PROJECT COMPLETED")
print("===================================")

print(

    f"\nModel Saved : {model_path}"

)

print(

    f"\nVisualization Saved : {visualization_dir}"

)