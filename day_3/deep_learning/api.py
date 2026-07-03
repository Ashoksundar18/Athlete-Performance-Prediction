from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
from pathlib import Path
import numpy as np

# ==========================================
# Load Model
# ==========================================

project_root = Path(__file__).resolve().parent.parent
model_path = project_root / "models" / "mobilenet_transfer.keras"

model = tf.keras.models.load_model(model_path)

# ==========================================
# FastAPI App
# ==========================================

app = FastAPI(
    title="Deep Learning API",
    description="Transfer Learning API using MobileNetV2",
    version="1.0"
)

# ==========================================
# Home
# ==========================================

@app.get("/")
def home():
    return {
        "status": "Running",
        "model": "MobileNetV2 Transfer Learning",
        "framework": "FastAPI"
    }

# ==========================================
# Health Check
# ==========================================

@app.get("/health")
def health():
    return {
        "status": "Healthy"
    }

# ==========================================
# Input Schema
# ==========================================

class PredictionInput(BaseModel):
    values: list[float]

# ==========================================
# Prediction Endpoint (Demo)
# ==========================================

@app.post("/predict")
def predict(data: PredictionInput):

    values = np.array(data.values)

    return {
        "message": "API Connected Successfully",
        "received_values": values.tolist(),
        "note": "Image prediction endpoint can be added by accepting uploaded images."
    }

# ==========================================
# Model Info
# ==========================================

@app.get("/model")
def model_info():

    return {
        "Model Name": "MobileNetV2",
        "Type": "Transfer Learning",
        "Classes": 10,
        "Framework": "TensorFlow/Keras"
    }