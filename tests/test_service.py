import shutil
from pathlib import Path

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


def test_analyze_csv_with_ground_truth_and_edge_cases(svc):
    csv_text = "\n".join([
        "id,gender,age,hypertension,heart_disease,ever_married,work_type,Residence_type,avg_glucose_level,bmi,smoking_status,stroke",
        "101,Male,72,1,1,Yes,Private,Urban,210.5,31.2,formerly smoked,1",
        "102,Female,64,0,0,Yes,Self-employed,Rural,185.0,N/A,never smoked,1",
        "103,Other,0.08,0,0,No,children,Rural,75.0,16.5,Unknown,0",
        "104,female,28,0,0,no,private,urban,84.2,,never smoked,0",
    ])
    out = svc.analyze_csv(csv_text, filename="test.csv")
    assert out["summary"]["valid_rows"] == 4
    assert out["summary"]["has_ground_truth"] is True
    assert out["summary"]["actual_stroke_cases"] == 2
    probs = [r["probability"] for r in out["results"]]
    assert probs == sorted(probs, reverse=True)
    ev = out["evaluation"]
    assert ev is not None
    assert {"Accuracy", "Precision", "Recall", "F1", "ROC-AUC"} <= set(ev["metrics"])
    cm = ev["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 4
    assert len(ev["threshold_sweep"]) > 10
    if out["shap_available"]:
        assert len(out["global_shap"]) > 0


def test_analyze_csv_without_ground_truth(svc):
    csv_text = "\n".join([
        "gender,age,hypertension,heart_disease,ever_married,work_type,Residence_type,avg_glucose_level,bmi,smoking_status",
        "Male,68,1,0,Yes,Private,Urban,165.0,29.5,smokes",
        "Female,30,0,0,No,Govt_job,Rural,88.0,22.1,never smoked",
    ])
    out = svc.analyze_csv(csv_text, filename="no_gt.csv")
    assert out["summary"]["valid_rows"] == 2
    assert out["summary"]["has_ground_truth"] is False
    assert out["evaluation"] is None
    assert all(r["actual_stroke"] is None for r in out["results"])


def test_analyze_csv_missing_column_raises(svc):
    with pytest.raises(ValueError, match="Missing column"):
        svc.analyze_csv("gender,age\nMale,50\n")


def test_json_bundle_parity_and_fallback(svc, tmp_path):
    json_src = Path(config.MODEL_PATH).with_suffix(".json")
    assert json_src.exists()
    json_svc = ModelService(json_src)
    assert json_svc.predict(PATIENT) == svc.predict(PATIENT)
    assert json_svc.info() == svc.info()

    # Corrupt .joblib alongside valid .json -> falls back to JSON transparently
    corrupt_joblib = tmp_path / "stroke_model.joblib"
    corrupt_joblib.write_bytes(b"not-a-valid-joblib")
    shutil.copy2(json_src, tmp_path / "stroke_model.json")
    fallback_svc = ModelService(corrupt_joblib)
    assert fallback_svc.predict(PATIENT) == svc.predict(PATIENT)


def test_analyze_csv_skips_invalid_rows_and_supports_50k_limit(svc):
    assert config.MAX_CSV_ROWS >= 50000
    csv_text = "\n".join([
        "id,gender,age,hypertension,heart_disease,ever_married,work_type,Residence_type,avg_glucose_level,bmi,smoking_status,stroke",
        "1,Male,70,1,0,Yes,Private,Urban,200.0,30.0,smokes,1",
        "2,Robot,40,0,0,No,Private,Rural,90.0,22.0,never smoked,0",
        "3,Female,-5,0,0,No,Private,Rural,90.0,22.0,never smoked,0",
    ])
    out = svc.analyze_csv(csv_text, filename="mixed.csv")
    assert out["summary"]["total_rows"] == 3
    assert out["summary"]["valid_rows"] == 1
    assert out["summary"]["skipped_rows"] == 2
    assert len(out["summary"]["skipped_errors"]) == 2
