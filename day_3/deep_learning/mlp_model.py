import pandas as pd
import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================
# Project Paths
# =====================================

from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent

data_dir = project_root / "day_1" / "data"
model_dir = project_root / "day_3" / "models"

model_dir.mkdir(parents=True, exist_ok=True)

# =====================================
# Load Dataset
# =====================================

X_train = pd.read_csv(data_dir / "X_train_processed.csv")
X_test = pd.read_csv(data_dir / "X_test_processed.csv")

y_train = pd.read_csv(data_dir / "y_train.csv").values.ravel()
y_test = pd.read_csv(data_dir / "y_test.csv").values.ravel()

print("=" * 50)
print("Dataset Loaded Successfully")
print("=" * 50)

print("Training Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# =====================================
# Build Neural Network
# =====================================

print("\nBuilding Neural Network...\n")

model = Sequential()

model.add(Dense(
    128,
    activation="relu",
    input_shape=(X_train.shape[1],)
))

model.add(Dense(
    64,
    activation="relu"
))

model.add(Dense(
    32,
    activation="relu"
))

model.add(Dense(
    1
))

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# =====================================
# Early Stopping
# =====================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

# =====================================
# Train Model
# =====================================

print("\nTraining Started...\n")

history = model.fit(

    X_train,

    y_train,

    validation_split=0.2,

    epochs=100,

    batch_size=32,

    callbacks=[early_stop],

    verbose=1

)

# =====================================
# Evaluate Model
# =====================================

print("\nEvaluating Model...\n")

loss, mae = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

y_pred = model.predict(
    X_test,
    verbose=0
).flatten()

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    y_pred
)

print("=" * 50)
print("Deep Learning Model Results")
print("=" * 50)

print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

# =====================================
# Save Model
# =====================================

model_path = model_dir / "sports_model.keras"

model.save(model_path)

print("\n===================================")
print("Deep Learning Completed Successfully")
print("===================================")

print(f"\nModel Saved To:\n{model_path}")