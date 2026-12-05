# Project 89 - Brain Stroke Detection with Traditional ML

Predicts stroke likelihood from routine clinical data (Kaggle Stroke Prediction Dataset) using
Logistic Regression, Decision Tree, Random Forest, SVM and XGBoost, with SMOTE for class imbalance,
GridSearchCV for tuning and SHAP for explanations. A FastAPI backend serves the model and a separate
browser frontend (plain HTML, CSS and JavaScript) talks to it over HTTP.

```
 Browser frontend            FastAPI backend              Model
 (frontend/, HTML+CSS+JS) -> (backend/main.py)  -> ModelService -> models/stroke_model.joblib
        HTTP + JSON                                  (backend/model_service.py)
```

The frontend and backend are separate programs: the frontend is static files served on port 3000,
the backend is a FastAPI service on port 8000. The frontend only talks to the model through the API.

## Folder layout

```
data/                      healthcare-dataset-stroke-data.csv
stroke_prediction.ipynb    full ML workflow (run this first, creates models/ and outputs/)
utils.py                   helpers shared by notebook and backend
backend/
  main.py                  FastAPI routes
  schemas.py               request/response validation (pydantic)
  model_service.py         loading the model, predict / explain / what-if
  config.py                paths, API key, CORS (overridable with environment variables)
frontend/
  index.html               page structure
  css/styles.css           styling (light and dark mode, responsive)
  js/config.js             default backend address
  js/api.js                fetch wrapper for every endpoint
  js/charts.js             small SVG charts (no libraries)
  js/app.js                UI logic
tests/                     pytest tests for the service and the API
models/  outputs/          created by the notebook
```

## Run it

```
pip install -r requirements.txt

1) jupyter notebook stroke_prediction.ipynb        # Run All, creates the model
2) uvicorn backend.main:app --reload --port 8000   # serves both API and frontend at http://localhost:8000
# Optional separate static server:
3) python -m http.server 3000 --directory frontend
```

Open http://localhost:8000 (or http://localhost:3000). API docs (try requests in the browser): http://localhost:8000/docs
Tests: `pytest -q`

If the frontend is served from another address or port, allow it on the backend:
`STROKE_CORS_ORIGINS="http://localhost:4000"`. If the backend is not on localhost:8000, change the address
with the Settings button in the page (or in `frontend/js/config.js`).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Is the API up and is a model loaded |
| GET | /api/v1/model/info | Model name, threshold, test metrics |
| GET | /api/v1/model/comparison | All models' metrics |
| POST | /api/v1/predict | Risk score and band for one patient |
| POST | /api/v1/predict/batch | Up to 500 patients |
| POST | /api/v1/analyze/csv | Full CSV scoring, ground-truth evaluation, and cohort SHAP |
| POST | /api/v1/explain | Prediction plus SHAP contributions |
| POST | /api/v1/whatif | Score curve when age, glucose or BMI changes |
| GET | /api/v1/data/stroke-rate?feature=age&bins=8 | Stroke rate per group |
| GET | /api/v1/figures/{name} | Plots produced by the notebook |
| GET | /api/v1/rules | Decision-tree rules |

Example:

```
curl -X POST http://localhost:8000/api/v1/predict -H "Content-Type: application/json" -d '{
  "gender":"Male","age":67,"hypertension":1,"heart_disease":0,"ever_married":"Yes",
  "work_type":"Private","Residence_type":"Urban","avg_glucose_level":160.5,
  "bmi":29.4,"smoking_status":"formerly smoked"}'
```

## Configuration (environment variables, backend)

| Variable | Default | Meaning |
|---|---|---|
| STROKE_API_KEY | (empty) | if set, requests need this value in the X-API-Key header (enter it under Settings in the page) |
| STROKE_CORS_ORIGINS | localhost/127.0.0.1 on ports 3000, 5500, 8080 | browser origins allowed to call the API |
| STROKE_MODEL_PATH | models/stroke_model.joblib | model file location |

Notes: SMOTE, the imputer and the scaler live inside one pipeline, so they are fitted on training folds
only. The model is chosen on cross-validated ROC-AUC (training data) and the test set is used once.
Patient data is not stored or logged by the API. This is a pre-screening prototype, not a medical device.
