import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from pathlib import Path

# ======================================
# Load Dataset
# ======================================

print("=" * 50)
print("Loading CIFAR-10 Dataset")
print("=" * 50)

(X_train, y_train), (X_test, y_test) = cifar10.load_data()

print("Training Images :", X_train.shape)
print("Testing Images  :", X_test.shape)

# ======================================
# Normalize Images
# ======================================

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# ======================================
# One Hot Encoding
# ======================================

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# ======================================
# Build CNN Model
# ======================================

print("\nBuilding CNN Model...\n")

model = Sequential()

# First Convolution Layer

model.add(
    Conv2D(
        filters=32,
        kernel_size=(3, 3),
        activation="relu",
        input_shape=(32, 32, 3)
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

# Second Convolution Layer

model.add(
    Conv2D(
        filters=64,
        kernel_size=(3, 3),
        activation="relu"
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

# Flatten Layer

model.add(Flatten())

# Fully Connected Layer

model.add(
    Dense(
        128,
        activation="relu"
    )
)

model.add(Dropout(0.5))

# Output Layer

model.add(
    Dense(
        10,
        activation="softmax"
    )
)

# ======================================
# Compile Model
# ======================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
# ======================================
# Early Stopping
# ======================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# ======================================
# Train Model
# ======================================

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ======================================
# Evaluate Model
# ======================================

print("\nEvaluating CNN...\n")

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("=" * 50)
print("CNN Results")
print("=" * 50)

print(f"Accuracy : {accuracy:.4f}")
print(f"Loss     : {loss:.4f}")

# ======================================
# Save Model
# ======================================

project_root = Path(__file__).resolve().parent.parent.parent

model_dir = project_root / "day_3" / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "cnn_model.keras"

model.save(model_path)

print("\n======================================")
print("CNN Model Saved Successfully")
print("======================================")

print(f"\nModel Saved To:\n{model_path}")

print("\n======================================")
print("Day 3 - CNN Completed Successfully")
print("======================================")