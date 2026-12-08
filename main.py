import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Load trained model
model = joblib.load("shipping_model.joblib")


class ShippingRequest(BaseModel):
    weight: float
    distance: float
    carrier: str
    dayPart: str
    exWeatherTag: str


@app.get("/")
def home():
    return {"message": "Shipping Prediction API is running"}


@app.post("/predict")
def predict_shipping(data: ShippingRequest):

    input_data = pd.DataFrame([{
        "weight": data.weight,
        "distance": data.distance,
        "carrier": data.carrier,
        "dayPart": data.dayPart,
        "exWeatherTag": data.exWeatherTag
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_cost": round(float(prediction), 2)
    }