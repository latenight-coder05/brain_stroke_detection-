from typing import Literal, Optional

from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    gender: Literal["Female", "Male", "Other"]
    age: float = Field(gt=0, le=120, description="Age in years")
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(ge=10, le=1000, description="mg/dL")
    bmi: Optional[float] = Field(default=None, ge=5, le=150, description="Optional, imputed if missing")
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


class CsvAnalyzeIn(BaseModel):
    csv_text: str = Field(min_length=1, description="Raw CSV contents")
    filename: Optional[str] = Field(default=None, description="Original uploaded filename")


class CsvPatientResult(BaseModel):
    row_index: int
    id: Optional[str] = None
    gender: str
    age: float
    hypertension: int
    heart_disease: int
    ever_married: str
    work_type: str
    Residence_type: str
    avg_glucose_level: float
    bmi: Optional[float] = None
    smoking_status: str
    actual_stroke: Optional[int] = None
    predicted_stroke: int
    probability: float
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    correct: Optional[bool] = None


class ConfusionCounts(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int


class RocPoint(BaseModel):
    fpr: float
    tpr: float


class ThresholdPoint(BaseModel):
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float


class CsvEvaluation(BaseModel):
    metrics: dict[str, Optional[float]]
    confusion_matrix: ConfusionCounts
    roc_curve: list[RocPoint]
    threshold_sweep: list[ThresholdPoint]


class GlobalShapItem(BaseModel):
    feature: str
    mean_abs_shap: float
    mean_shap: float


class CsvSummary(BaseModel):
    filename: Optional[str] = None
    total_rows: int
    valid_rows: int
    skipped_rows: int
    skipped_errors: list[str] = []
    has_ground_truth: bool
    actual_stroke_cases: Optional[int] = None
    risk_counts: dict[str, int]
    avg_probability: float
    median_probability: float
    max_probability: float
    threshold: float
    model: str


class CsvAnalysisOut(BaseModel):
    summary: CsvSummary
    results: list[CsvPatientResult]
    evaluation: Optional[CsvEvaluation] = None
    global_shap: list[GlobalShapItem] = []
    shap_available: bool
