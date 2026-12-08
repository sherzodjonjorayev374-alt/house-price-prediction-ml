"""Serve the trained model: uvicorn api:app --reload"""
import __main__

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from train import add_features

# The pipeline was pickled from `python train.py`, so add_features lives in __main__.
__main__.add_features = add_features

bundle = joblib.load("model.joblib")
app = FastAPI(title="House Price Prediction API")


class House(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


@app.post("/predict")
def predict(h: House):
    df = pd.DataFrame([h.model_dump()])[bundle["features"]]
    value = float(bundle["pipeline"].predict(df)[0]) * 100_000
    return {"predicted_price_usd": round(value, 2)}
