import pytest

from backend import config
from backend.model_service import ModelService, stroke_rate_by

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="train the model with the notebook first")

PATIENT = {"gender": "Male", "age": 67, "hypertension": 1, "heart_disease": 0, "ever_married": "Yes",
           "work_type": "Private", "Residence_type": "Urban", "avg_glucose_level": 160.5, "bmi": 29.4,
           "smoking_status": "formerly smoked"}


@pytest.fixture(scope="module")
def svc():
    return ModelService()


def test_predict_range_and_band(svc):
    out = svc.predict(PATIENT)
    assert 0 <= out["probability"] <= 1
    assert out["risk_band"] in {"LOW", "MEDIUM", "HIGH"}


def test_missing_bmi_is_accepted(svc):
    out = svc.predict({**PATIENT, "bmi": None})
    assert 0 <= out["probability"] <= 1


def test_older_patient_scores_higher(svc):
    assert svc.predict({**PATIENT, "age": 80})["probability"] > svc.predict({**PATIENT, "age": 25})["probability"]


def test_batch_matches_single(svc):
    batch = svc.predict_batch([PATIENT, {**PATIENT, "age": 30}])
    assert len(batch) == 2
    assert batch[0]["probability"] == svc.predict(PATIENT)["probability"]


def test_whatif_points(svc):
    w = svc.whatif(PATIENT, "age")
    assert len(w["points"]) > 10 and w["variable"] == "age"


def test_stroke_rate_groups():
    rows = stroke_rate_by("hypertension")
    assert {r["group"] for r in rows} == {"0", "1"}
    with pytest.raises(ValueError):
        stroke_rate_by("not_a_column")
