
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib

# Load trained model
saved = joblib.load("startup-model.joblib")
model = saved["model"]

app = FastAPI(
    title="Startup Success Prediction API",
    description="Predict Startup Status using Machine Learning"
)

# Four inputs matching app.py
class StartupData(BaseModel):

    funding_total_usd: float = Field(
        ..., ge=0, description="Total Funding in USD"
    )

    funding_rounds: int = Field(
        ..., ge=0, description="Number of Funding Rounds"
    )

    relationships: int = Field(
        ..., ge=0, description="Number of Relationships"
    )

    milestones: int = Field(
        ..., ge=0, description="Number of Milestones"
    )


@app.get("/")
def home():
    return {
        "message": "Startup Prediction API is running"
    }


@app.post("/predict")
def predict(data: StartupData):

    input_data = pd.DataFrame([{
        "age_first_funding_year": 1.0,
        "age_last_funding_year": 3.0,
        "relationships": data.relationships,
        "funding_rounds": data.funding_rounds,
        "funding_total_usd": data.funding_total_usd,
        "milestones": data.milestones,
        "avg_participants": 2.0,
        "is_top500": 1,
        "has_VC": 1,
        "has_angel": 0,
        "has_roundA": 1,
        "has_roundB": 0,
        "has_roundC": 0,
        "has_roundD": 0,
        "category_code": "software",
        "state_code": "CA"
    }])

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    probability_result = {
        str(label): round(float(prob), 4)
        for label, prob in zip(model.classes_, probabilities)
    }

    return {
        "prediction": str(prediction),
        "probabilities": probability_result
    }
