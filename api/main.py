"""Churn prediction API. Run with: uvicorn api.main:app --reload  (docs at /docs)"""
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
CARD_PATH = ROOT / "models" / "model_card.json"

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

YesNo = Literal["Yes", "No"]
YesNoNoService = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """One customer, with the same fields as the training data. Invalid values get a 422 error."""
    gender: Literal["Male", "Female"]
    SeniorCitizen: YesNo
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoService
    OnlineBackup: YesNoNoService
    DeviceProtection: YesNoNoService
    TechSupport: YesNoNoService
    StreamingTV: YesNoNoService
    StreamingMovies: YesNoNoService
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    model_config = {"json_schema_extra": {"example": {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No", "tenure": 2,
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5, "TotalCharges": 171.0,
    }}}


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_level: Literal["low", "medium", "high"]
    threshold: float


_model = None
_card: dict = {}


def get_model():
    global _model, _card
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, "Model not trained yet. Run: python -m src.churn.train")
        _model = joblib.load(MODEL_PATH)
        _card = json.loads(CARD_PATH.read_text())
    return _model


def risk_level(p: float, threshold: float) -> str:
    if p >= threshold:
        return "high"
    return "medium" if p >= threshold / 2 else "low"


def predict_frame(customers: list[Customer]) -> list[Prediction]:
    model = get_model()
    threshold = _card["threshold"]
    frame = pd.DataFrame([c.model_dump() for c in customers])
    probabilities = model.predict_proba(frame)[:, 1]
    return [
        Prediction(churn_probability=round(float(p), 4), will_churn=bool(p >= threshold),
                   risk_level=risk_level(float(p), threshold), threshold=threshold)
        for p in probabilities
    ]


@app.get("/health")
def health():
    get_model()
    return {"status": "ok", "model": _card["model"], "trained_at": _card["trained_at"]}


@app.get("/model")
def model_info():
    get_model()
    return _card


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return predict_frame([customer])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(customers: list[Customer]):
    if not 1 <= len(customers) <= 1000:
        raise HTTPException(400, "Send between 1 and 1000 customers")
    return predict_frame(customers)
