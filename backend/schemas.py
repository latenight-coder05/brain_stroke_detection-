from typing import Literal, Optional

from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    gender: Literal["Female", "Male"]
    age: float = Field(ge=0.1, le=120, description="Age in years")
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(ge=30, le=500, description="mg/dL")
    bmi: Optional[float] = Field(default=None, ge=10, le=100, description="Optional, imputed if missing")
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Male", "age": 67, "hypertension": 1, "heart_disease": 0,
                "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
                "avg_glucose_level": 160.5, "bmi": 29.4, "smoking_status": "formerly smoked",
            }
        }
    }


class PredictionOut(BaseModel):
    probability: float
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    threshold: float
    model: str


class Contribution(BaseModel):
    feature: str
    value: float


class ExplanationOut(PredictionOut):
    explanation_available: bool
    contributions: list[Contribution] = []
    message: Optional[str] = None


class BatchIn(BaseModel):
    patients: list[PatientInput] = Field(min_length=1)


class BatchOut(BaseModel):
    count: int
    results: list[PredictionOut]


class WhatIfIn(BaseModel):
    patient: PatientInput
    variable: Literal["age", "avg_glucose_level", "bmi"]


class WhatIfPoint(BaseModel):
    x: float
    probability: float


class WhatIfOut(BaseModel):
    variable: str
    threshold: float
    points: list[WhatIfPoint]


class ModelInfo(BaseModel):
    model: str
    threshold: float
    test_metrics: dict[str, float]
    best_params: dict
    features: list[str]


class HealthOut(BaseModel):
    status: str
    model_loaded: bool
    shap_available: bool
