import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from pathlib import Path

# ==========================================
# Load CIFAR-10 Dataset
# ==========================================

print("=" * 50)
print("Loading CIFAR-10 Dataset")
print("=" * 50)

(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# Normalize
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Resize images for MobileNetV2
X_train = tf.image.resize(X_train, (96, 96))
X_test = tf.image.resize(X_test, (96, 96))

# One Hot Encoding
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

print("Training Images :", X_train.shape)
print("Testing Images  :", X_test.shape)

# ==========================================
# Load MobileNetV2
# ==========================================

print("\nLoading MobileNetV2...\n")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(96, 96, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# ==========================================
# Build Transfer Learning Model
# ==========================================

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
output = Dense(10, activation="softmax")(x)

model = Model(
    inputs=base_model.input,
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# Early Stopping
# ==========================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# ==========================================
# Train
# ==========================================

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=5,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# ==========================================
# Evaluate
# ==========================================

print("\nEvaluating Model...\n")

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("=" * 50)
print("Transfer Learning Results")
print("=" * 50)

print(f"Accuracy : {accuracy:.4f}")
print(f"Loss     : {loss:.4f}")

# ==========================================
# Save Model
# ==========================================

# ==========================================
# Save Model
# ==========================================

from pathlib import Path

# level1 folder
project_root = Path(__file__).resolve().parent.parent.parent

# Create day_3/models folder if it doesn't exist
models_dir = project_root / "day_3" / "models"
models_dir.mkdir(parents=True, exist_ok=True)

# Save model
model_path = models_dir / "mobilenet_transfer.keras"

model.save(model_path)

print("\n======================================")
print("Transfer Learning Completed")
print("======================================")

print(f"\nModel Saved To:\n{model_path}")