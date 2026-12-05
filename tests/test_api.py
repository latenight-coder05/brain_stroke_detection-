import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.main import app

PATIENT = {"gender": "Female", "age": 72, "hypertension": 1, "heart_disease": 1, "ever_married": "Yes",
           "work_type": "Self-employed", "Residence_type": "Rural", "avg_glucose_level": 190.0,
           "bmi": 31.0, "smoking_status": "smokes"}

needs_model = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="train the model with the notebook first")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:      # `with` runs the startup (model loading)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and "model_loaded" in r.json()


@needs_model
def test_predict_ok(client):
    r = client.post("/api/v1/predict", json=PATIENT)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1 and body["risk_band"] in {"LOW", "MEDIUM", "HIGH"}


@needs_model
def test_predict_without_bmi(client):
    p = {k: v for k, v in PATIENT.items() if k != "bmi"}
    assert client.post("/api/v1/predict", json=p).status_code == 200


@needs_model
@pytest.mark.parametrize("field,bad", [("age", -5), ("age", 300), ("gender", "Robot"),
                                       ("avg_glucose_level", 5), ("hypertension", 2)])
def test_validation_errors(client, field, bad):
    r = client.post("/api/v1/predict", json={**PATIENT, field: bad})
    assert r.status_code == 422


@needs_model
def test_explain_shape(client):
    r = client.post("/api/v1/explain", json=PATIENT)
    assert r.status_code == 200
    assert "explanation_available" in r.json()


@needs_model
def test_batch_and_limit(client):
    r = client.post("/api/v1/predict/batch", json={"patients": [PATIENT, PATIENT]})
    assert r.status_code == 200 and r.json()["count"] == 2
    assert client.post("/api/v1/predict/batch", json={"patients": []}).status_code == 422


@needs_model
def test_whatif(client):
    r = client.post("/api/v1/whatif", json={"patient": PATIENT, "variable": "avg_glucose_level"})
    assert r.status_code == 200 and len(r.json()["points"]) > 10


def test_unknown_figure_is_404(client):
    assert client.get("/api/v1/figures/../../etc/passwd").status_code in (404, 422)
    assert client.get("/api/v1/figures/not_allowed").status_code == 404


def test_data_endpoint_rejects_unknown_feature(client):
    assert client.get("/api/v1/data/stroke-rate", params={"feature": "nope"}).status_code == 400


def test_api_key_enforced(client, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    assert client.get("/api/v1/model/info").status_code == 401
    assert client.get("/api/v1/model/info", headers={"X-API-Key": "wrong"}).status_code == 401


def test_frontend_root_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Stroke Risk Pre-Screening" in r.text


@needs_model
def test_analyze_csv_endpoint(client):
    csv_text = "\n".join([
        "id,gender,age,hypertension,heart_disease,ever_married,work_type,Residence_type,avg_glucose_level,bmi,smoking_status,stroke",
        "1,Male,75,1,0,Yes,Private,Urban,205.0,30.1,formerly smoked,1",
        "2,Female,25,0,0,No,Private,Rural,82.0,21.4,never smoked,0",
    ])
    r = client.post("/api/v1/analyze/csv", json={"csv_text": csv_text, "filename": "unit_test.csv"})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["filename"] == "unit_test.csv"
    assert body["summary"]["valid_rows"] == 2
    assert body["evaluation"] is not None


@needs_model
def test_analyze_csv_endpoint_bad_csv_returns_400(client):
    r = client.post("/api/v1/analyze/csv", json={"csv_text": "gender,age\nMale,40\n"})
    assert r.status_code == 400


def test_root_entrypoint_exports_app():
    from main import app as root_app
    assert root_app is app
