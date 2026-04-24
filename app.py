from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import os

# ================= APP =================
app = FastAPI()

# ================= CORS =================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= LOAD MODEL =================
MODEL_PATH = "models/model.pkl"
SCALER_PATH = "models/scaler.pkl"

model = None
scaler = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)

if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)

# ================= INPUT =================
class InputData(BaseModel):
    amount: float
    time: float
    country_risk: float

# ================= ROUTES =================
@app.get("/")
def home():
    return {"message": "AI Fraud API running 🚀"}

@app.post("/predict")
def predict(data: InputData):

    # input
    x = np.array([[data.amount, data.time, data.country_risk]])

    # scaler (if exists)
    if scaler:
        x = scaler.transform(x)

    # model prediction
    if model:
        score = float(model.predict(x)[0])
    else:
        # fallback (only if model not found)
        score = float(np.mean(x))

    threshold = 0.7
    fraud = score > threshold

    return {
        "fraud_score": score,
        "fraud": fraud
    }