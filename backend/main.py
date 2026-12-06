"""Stroke risk API.

Run from the project root:
    uvicorn backend.main:app --reload --port 8000
Interactive docs: http://localhost:8000/docs
"""
import importlib.util
import logging
import secrets
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.model_service import ModelService, stroke_rate_by
from backend.schemas import (BatchIn, BatchOut, CsvAnalysisOut, CsvAnalyzeIn,
                             ExplanationOut, HealthOut, ModelInfo, PatientInput,
                             PredictionOut, WhatIfIn, WhatIfOut)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("stroke.api")


def _load_service() -> ModelService | None:
    try:
        return ModelService()
    except FileNotFoundError:
        log.error("model file not found at %s - run the notebook first", config.MODEL_PATH)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = _load_service()
    yield


app = FastAPI(
    title="Stroke Risk Pre-Screening API",
    version="1.0.0",
    description="Serves the Project 89 stroke model. Decision-support prototype, not a medical device.",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_origin_regex=config.CORS_ORIGIN_REGEX or None,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)   # lets the separate frontend call us


# ------------------------------------------------------------ dependencies
def verify_key(x_api_key: str = Header(default="")):
    if config.API_KEY and not secrets.compare_digest(x_api_key, config.API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _ensure_service(request: Request) -> ModelService | None:
    if not hasattr(request.app.state, "service"):
        request.app.state.service = _load_service()
    return request.app.state.service


def get_service(request: Request) -> ModelService:
    svc = _ensure_service(request)
    if svc is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train it with the notebook first.")
    return svc


# ------------------------------------------------------------------ routes
@app.get("/health", response_model=HealthOut, tags=["system"])
def health(request: Request):
    svc = _ensure_service(request)
    return {"status": "ok" if svc else "model_missing", "model_loaded": svc is not None,
            "shap_available": importlib.util.find_spec("shap") is not None}


api = APIRouter(prefix="/api/v1", dependencies=[Depends(verify_key)])


@api.get("/model/info", response_model=ModelInfo, tags=["model"])
def model_info(svc: ModelService = Depends(get_service)):
    return svc.info()


@api.get("/model/comparison", tags=["model"])
def model_comparison():
    path = config.OUTPUTS_DIR / "model_comparison.csv"
    if not path.exists():
        raise HTTPException(404, "model_comparison.csv not found. Run the notebook first.")
    df = pd.read_csv(path, index_col=0).reset_index(names="model")
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


@api.post("/predict", response_model=PredictionOut, tags=["prediction"])
def predict(patient: PatientInput, svc: ModelService = Depends(get_service)):
    out = svc.predict(patient.model_dump())
    log.info("predict -> %s (%.3f)", out["risk_band"], out["probability"])   # no patient data in logs
    return out


@api.post("/predict/batch", response_model=BatchOut, tags=["prediction"])
def predict_batch(body: BatchIn, svc: ModelService = Depends(get_service)):
    if len(body.patients) > config.MAX_BATCH:
        raise HTTPException(413, f"At most {config.MAX_BATCH} patients per request")
    results = svc.predict_batch([p.model_dump() for p in body.patients])
    return {"count": len(results), "results": results}


@api.post("/analyze/csv", response_model=CsvAnalysisOut, tags=["prediction"])
def analyze_csv(body: CsvAnalyzeIn, svc: ModelService = Depends(get_service)):
    try:
        out = svc.analyze_csv(body.csv_text, filename=body.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))
    log.info("analyze_csv -> %d/%d rows scored (gt=%s)",
             out["summary"]["valid_rows"], out["summary"]["total_rows"], out["summary"]["has_ground_truth"])
    return JSONResponse(content=out)


@api.post("/explain", response_model=ExplanationOut, tags=["prediction"])
def explain(patient: PatientInput, svc: ModelService = Depends(get_service)):
    return svc.explain(patient.model_dump())


@api.post("/whatif", response_model=WhatIfOut, tags=["prediction"])
def whatif(body: WhatIfIn, svc: ModelService = Depends(get_service)):
    return svc.whatif(body.patient.model_dump(), body.variable)


@api.get("/data/stroke-rate", tags=["data"])
def data_stroke_rate(feature: str = Query(...), bins: int = Query(8, ge=3, le=20)):
    try:
        return stroke_rate_by(feature, bins)
    except ValueError as e:
        raise HTTPException(400, str(e))


@api.get("/figures/{name}", tags=["data"])
def figure(name: str):
    path = config.OUTPUTS_DIR / f"{name}.png"
    if name not in config.FIGURES or not path.exists():
        raise HTTPException(404, "Figure not found. Run the notebook first.")
    return FileResponse(path, media_type="image/png")


@api.get("/rules", response_class=PlainTextResponse, tags=["data"])
def rules():
    path = config.OUTPUTS_DIR / "decision_rules.txt"
    if not path.exists():
        raise HTTPException(404, "decision_rules.txt not found. Run the notebook first.")
    return path.read_text()


app.include_router(api)

if config.FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
