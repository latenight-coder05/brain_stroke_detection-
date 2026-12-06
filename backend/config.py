import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(os.getenv("STROKE_MODEL_PATH", ROOT / "models" / "stroke_model.joblib"))
OUTPUTS_DIR = Path(os.getenv("STROKE_OUTPUTS_DIR", ROOT / "outputs"))
DATA_PATH = Path(os.getenv("STROKE_DATA_PATH", ROOT / "data" / "healthcare-dataset-stroke-data.csv"))
FRONTEND_DIR = Path(os.getenv("STROKE_FRONTEND_DIR", ROOT / "frontend"))

# If set, every request (except /health) must send this value in the X-API-Key header.
API_KEY = os.getenv("STROKE_API_KEY", "")

# Origins the browser frontend may call from. Add yours with STROKE_CORS_ORIGINS="http://a,http://b".
_default_origins = ("http://localhost:3000,http://127.0.0.1:3000,http://localhost:5500,"
                    "http://127.0.0.1:5500,http://localhost:8080,http://127.0.0.1:8080,"
                    "http://localhost:8000,http://127.0.0.1:8000")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("STROKE_CORS_ORIGINS", _default_origins).split(",") if o.strip()]
CORS_ORIGIN_REGEX = os.getenv("STROKE_CORS_ORIGIN_REGEX", r"https://.*\.vercel\.app")

MAX_BATCH = 500
MAX_CSV_ROWS = 100000

# figures the API is allowed to serve (whitelist, so nobody can read arbitrary files)
FIGURES = {
    "class_balance", "eda_numeric", "eda_categorical", "eda_correlation", "roc_curves",
    "confusion_matrices", "final_confusion_matrix", "threshold_tradeoff", "lr_odds_ratios",
    "rf_importance", "shap_summary", "shap_bar", "shap_single_patient",
}
