from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

@app.get("/")
def home():
    return {"message": "API is working 🚀"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    processed = preprocessor.transform(df)

    pred = model.predict(processed)
    proba = model.predict_proba(processed)

    return {
        "prediction": int(pred[0]),
        "probability": float(proba[0][1])
    }