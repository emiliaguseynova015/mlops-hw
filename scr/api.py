import os
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="MLOps Price Prediction API")

MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/model.pkl")
model = None


@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        print("Модель успешно загружена!")
    else:
        print(f"Внимание: Файл модели не найден по пути {MODEL_PATH}")


class InputData(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.post("/predict")
def predict(data: InputData):
    if model is None:
        raise HTTPException(status_code=500, detail="Модель не загружена")

    input_dict = data.dict()
    df = pd.DataFrame([input_dict])

    try:
        prediction = model.predict(df)[0]
        return {"prediction": float(prediction)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
