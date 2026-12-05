"""All the model logic lives here, with no web framework imports, so it can be tested on its own."""
import importlib.util
import io
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import utils
from backend import config
from backend.schemas import PatientInput

log = logging.getLogger("stroke.service")

WHATIF_RANGES = {
    "age": np.arange(1, 101, 2),
    "avg_glucose_level": np.arange(50, 301, 5),
    "bmi": np.arange(10, 60.5, 1),
}

_CANONICAL_LOOKUP = {
    "gender": {"female": "Female", "male": "Male", "other": "Other"},
    "ever_married": {"yes": "Yes", "no": "No", "true": "Yes", "false": "No", "1": "Yes", "0": "No"},
    "work_type": {
        "private": "Private",
        "self-employed": "Self-employed",
        "self_employed": "Self-employed",
        "govt_job": "Govt_job",
        "govt job": "Govt_job",
        "children": "children",
        "never_worked": "Never_worked",
        "never worked": "Never_worked",
    },
    "Residence_type": {"urban": "Urban", "rural": "Rural"},
    "smoking_status": {
        "never smoked": "never smoked",
        "formerly smoked": "formerly smoked",
        "smokes": "smokes",
        "unknown": "Unknown",
    },
}


def _clean_text(val, field: str) -> str:
    if pd.isna(val):
        raise ValueError(f"{field} is missing")
    s = str(val).strip()
    mapping = _CANONICAL_LOOKUP.get(field)
    if mapping and s.lower() in mapping:
        return mapping[s.lower()]
    return s


def _clean_binary(val, field: str) -> int:
    if pd.isna(val):
        raise ValueError(f"{field} is missing")
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"yes", "true", "1", "1.0"}:
            return 1
        if low in {"no", "false", "0", "0.0"}:
            return 0
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be 0 or 1") from exc
    if num not in (0.0, 1.0):
        raise ValueError(f"{field} must be 0 or 1")
    return int(num)


def _clean_float(val, field: str, optional: bool = False):
    if pd.isna(val) or (isinstance(val, str) and val.strip().upper() in {"", "N/A", "NA", "NULL", "NONE", "NAN"}):
        if optional:
            return None
        raise ValueError(f"{field} is missing")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number") from exc
    if np.isnan(num) or np.isinf(num):
        if optional:
            return None
        raise ValueError(f"{field} must be finite")
    return num


def _load_json_bundle(json_path: Path) -> dict:
    """Reconstruct a fitted inference/SHAP bundle from a portable JSON export."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    num_cols = payload["num_cols"]
    cat_cols = payload["cat_cols"]
    bin_cols = payload["bin_cols"]
    all_cols = payload["all_cols"]

    bg_df = pd.DataFrame(payload["background"])[all_cols]
    bg_df["bmi"] = pd.to_numeric(bg_df["bmi"], errors="coerce")

    prep = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(
                    categories=payload["cat_categories"],
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                cat_cols,
            ),
            ("bin", "passthrough", bin_cols),
        ]
    )
    clf = LogisticRegression(**payload.get("best_params", {}))
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    y_dummy = np.arange(len(bg_df)) % 2
    pipe.fit(bg_df, y_dummy)

    num_pipe = pipe.named_steps["prep"].named_transformers_["num"]
    num_pipe.named_steps["imp"].statistics_ = np.asarray(payload["imputer_statistics"], dtype=np.float64)
    scaler = num_pipe.named_steps["scale"]
    scaler.mean_ = np.asarray(payload["scaler_mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(payload["scaler_scale"], dtype=np.float64)
    scaler.var_ = np.asarray(payload["scaler_var"], dtype=np.float64)
    scaler.n_samples_seen_ = np.int64(payload["scaler_n_samples_seen"])

    fitted_clf = pipe.named_steps["clf"]
    fitted_clf.coef_ = np.asarray(payload["coef"], dtype=np.float64)
    fitted_clf.intercept_ = np.asarray(payload["intercept"], dtype=np.float64)
    fitted_clf.classes_ = np.asarray(payload["classes"], dtype=np.int64)

    return {
        "pipeline": pipe,
        "model_name": payload["model_name"],
        "threshold": float(payload["threshold"]),
        "background": bg_df,
        "test_metrics": payload["test_metrics"],
        "best_params": payload["best_params"],
    }


class ModelService:
    def __init__(self, path=config.MODEL_PATH):
        model_path = Path(path)
        json_path = model_path.with_suffix(".json")
        if model_path.suffix == ".json" and model_path.exists():
            self.bundle = _load_json_bundle(model_path)
        elif model_path.exists():
            try:
                self.bundle = joblib.load(model_path)
            except Exception as exc:
                if not json_path.exists():
                    raise
                log.warning("joblib load failed (%s); falling back to %s", exc, json_path)
                self.bundle = _load_json_bundle(json_path)
        elif json_path.exists():
            self.bundle = _load_json_bundle(json_path)
        else:
            raise FileNotFoundError(model_path)
        self.pipeline = self.bundle["pipeline"]
        self.threshold = float(self.bundle["threshold"])
        self.name = self.bundle["model_name"]
        self.shap_available = importlib.util.find_spec("shap") is not None
        log.info("loaded %s (threshold %.2f)", self.name, self.threshold)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def to_frame(patients):
        """List of dicts -> DataFrame with the columns/order the pipeline was trained on."""
        df = pd.DataFrame(patients)
        df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")   # None -> NaN, imputed in the pipeline
        return df[utils.ALL_COLS]

    def _score(self, df):
        return self.pipeline.predict_proba(df)[:, 1]

    def _out(self, p):
        return {"probability": round(float(p), 4), "risk_band": utils.risk_band(p, self.threshold),
                "threshold": self.threshold, "model": self.name}

    # ------------------------------------------------------------ operations
    def predict(self, patient):
        p = self._score(self.to_frame([patient]))[0]
        return self._out(p)

    def predict_batch(self, patients):
        probs = self._score(self.to_frame(patients))
        return [self._out(p) for p in probs]

    def explain(self, patient, top_n=8):
        df = self.to_frame([patient])
        out = self._out(self._score(df)[0])
        if not self.shap_available:
            return {**out, "explanation_available": False, "contributions": [],
                    "message": "shap is not installed on the server"}
        contrib = utils.explain_row(self.bundle, df)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top_n)
        return {**out, "explanation_available": True, "message": None,
                "contributions": [{"feature": f, "value": round(float(v), 5)} for f, v in top.items()]}

    def whatif(self, patient, variable):
        xs = WHATIF_RANGES[variable]
        val = patient.get(variable)
        if val is not None:
            if variable == "bmi" and val > xs[-1]:
                xs = np.arange(10, float(val) + 5.5, 1)
            elif variable == "avg_glucose_level" and val > xs[-1]:
                xs = np.arange(50, float(val) + 15, 5)
        grid = pd.concat([self.to_frame([patient])] * len(xs), ignore_index=True)
        grid[variable] = xs
        probs = self._score(grid)
        return {"variable": variable, "threshold": self.threshold,
                "points": [{"x": float(x), "probability": round(float(p), 4)} for x, p in zip(xs, probs)]}

    def info(self):
        return {"model": self.name, "threshold": self.threshold,
                "test_metrics": self.bundle["test_metrics"],
                "best_params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                for k, v in self.bundle["best_params"].items()},
                "features": utils.ALL_COLS}

    def analyze_csv(self, csv_text: str, filename: str | None = None, max_rows: int = config.MAX_CSV_ROWS):
        """Parse an uploaded CSV, validate & score all rows, and return evaluation + cohort SHAP."""
        try:
            raw_df = pd.read_csv(
                io.StringIO(csv_text.lstrip("\ufeff")),
                keep_default_na=True,
                na_values=["N/A", "NA", "null", "NULL", ""],
            )
        except Exception as exc:
            raise ValueError(f"Could not parse CSV: {exc}") from exc

        raw_df.columns = [str(c).strip() for c in raw_df.columns]
        col_lookup = {c.lower(): c for c in raw_df.columns}
        missing = [c for c in utils.ALL_COLS if c.lower() not in col_lookup]
        if missing:
            raise ValueError(f"Missing column(s): {', '.join(missing)}")

        if len(raw_df) == 0:
            raise ValueError("The CSV file has no data rows.")
        if len(raw_df) > max_rows:
            raise ValueError(f"CSV has {len(raw_df)} rows; maximum supported is {max_rows}.")

        id_col = col_lookup.get("id")
        stroke_col = col_lookup.get("stroke")

        valid_records, row_meta, skipped_errors = [], [], []
        for idx, row in raw_df.iterrows():
            row_num = int(idx) + 2  # 1-based CSV line including header
            try:
                payload = {
                    "gender": _clean_text(row[col_lookup["gender"]], "gender"),
                    "age": _clean_float(row[col_lookup["age"]], "age"),
                    "hypertension": _clean_binary(row[col_lookup["hypertension"]], "hypertension"),
                    "heart_disease": _clean_binary(row[col_lookup["heart_disease"]], "heart_disease"),
                    "ever_married": _clean_text(row[col_lookup["ever_married"]], "ever_married"),
                    "work_type": _clean_text(row[col_lookup["work_type"]], "work_type"),
                    "Residence_type": _clean_text(row[col_lookup["residence_type"]], "Residence_type"),
                    "avg_glucose_level": _clean_float(row[col_lookup["avg_glucose_level"]], "avg_glucose_level"),
                    "bmi": _clean_float(row[col_lookup["bmi"]], "bmi", optional=True),
                    "smoking_status": _clean_text(row[col_lookup["smoking_status"]], "smoking_status"),
                }
                validated = PatientInput(**payload).model_dump()
                actual = None
                if stroke_col is not None and not pd.isna(row[stroke_col]):
                    actual = _clean_binary(row[stroke_col], "stroke")
                row_id = None
                if id_col is not None and not pd.isna(row[id_col]):
                    val = row[id_col]
                    row_id = str(int(val)) if isinstance(val, (int, float)) and float(val).is_integer() else str(val).strip()
                valid_records.append(validated)
                row_meta.append({"row_index": int(idx) + 1, "id": row_id, "actual_stroke": actual})
            except (ValidationError, ValueError) as exc:
                if len(skipped_errors) < 10:
                    msg = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
                    skipped_errors.append(f"Row {row_num}: {msg}")

        skipped_rows = len(raw_df) - len(valid_records)
        if not valid_records:
            detail = f" ({'; '.join(skipped_errors[:3])})" if skipped_errors else ""
            raise ValueError(f"No valid patient rows found in CSV{detail}.")

        df = self.to_frame(valid_records)
        probs = self._score(df)

        results = []
        risk_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
        for rec, meta, p in zip(valid_records, row_meta, probs):
            p_val = round(float(p), 4)
            band = utils.risk_band(p_val, self.threshold)
            pred = int(p_val >= self.threshold)
            risk_counts[band] += 1
            actual = meta["actual_stroke"]
            correct = (pred == actual) if actual is not None else None
            results.append({
                "row_index": meta["row_index"],
                "id": meta["id"],
                **rec,
                "actual_stroke": actual,
                "predicted_stroke": pred,
                "probability": p_val,
                "risk_band": band,
                "correct": correct,
            })

        results.sort(key=lambda r: r["probability"], reverse=True)

        gt_rows = [r for r in results if r["actual_stroke"] is not None]
        has_gt = len(gt_rows) > 0
        evaluation = self._evaluate_ground_truth(gt_rows) if has_gt else None
        global_shap = self._compute_global_shap(df)

        summary = {
            "filename": filename,
            "total_rows": len(raw_df),
            "valid_rows": len(valid_records),
            "skipped_rows": skipped_rows,
            "skipped_errors": skipped_errors,
            "has_ground_truth": has_gt,
            "actual_stroke_cases": sum(r["actual_stroke"] for r in gt_rows) if has_gt else None,
            "risk_counts": risk_counts,
            "avg_probability": round(float(np.mean(probs)), 4),
            "median_probability": round(float(np.median(probs)), 4),
            "max_probability": round(float(np.max(probs)), 4),
            "threshold": self.threshold,
            "model": self.name,
        }
        return {
            "summary": summary,
            "results": results,
            "evaluation": evaluation,
            "global_shap": global_shap,
            "shap_available": self.shap_available,
        }

    def _evaluate_ground_truth(self, gt_rows):
        y_true = np.array([r["actual_stroke"] for r in gt_rows], dtype=int)
        y_prob = np.array([r["probability"] for r in gt_rows], dtype=float)
        y_pred = (y_prob >= self.threshold).astype(int)

        tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
        two_classes = len(np.unique(y_true)) == 2
        roc_auc = float(roc_auc_score(y_true, y_prob)) if two_classes else None

        roc_pts = []
        if two_classes:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            if len(fpr) > 80:
                idxs = np.unique(np.linspace(0, len(fpr) - 1, 80, dtype=int))
                fpr, tpr = fpr[idxs], tpr[idxs]
            roc_pts = [{"fpr": round(float(x), 4), "tpr": round(float(y), 4)} for x, y in zip(fpr, tpr)]

        sweep = []
        for t in np.linspace(0.05, 0.95, 37):
            p_t = (y_prob >= t).astype(int)
            sweep.append({
                "threshold": round(float(t), 3),
                "accuracy": round(float(accuracy_score(y_true, p_t)), 4),
                "precision": round(float(precision_score(y_true, p_t, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, p_t, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, p_t, zero_division=0)), 4),
            })

        return {
            "metrics": {
                "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "ROC-AUC": round(roc_auc, 4) if roc_auc is not None else None,
            },
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "roc_curve": roc_pts,
            "threshold_sweep": sweep,
        }

    def _compute_global_shap(self, df: pd.DataFrame, top_n: int = 12):
        if not self.shap_available or len(df) == 0:
            return []
        cap = 30 if self.name == "SVM" else 200
        sample = df.sample(min(len(df), cap), random_state=42) if len(df) > cap else df
        try:
            names, sv, _ = utils.shap_values(self.name, self.pipeline, sample, self.bundle["background"])
        except Exception as exc:
            log.warning("cohort SHAP failed: %s", exc)
            return []
        mean_abs = np.abs(sv).mean(axis=0)
        mean_signed = sv.mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:top_n]
        return [
            {
                "feature": names[i],
                "mean_abs_shap": round(float(mean_abs[i]), 5),
                "mean_shap": round(float(mean_signed[i]), 5),
            }
            for i in order
        ]


# ------------------------------------------------------- dataset summaries
def stroke_rate_by(feature, bins=8):
    """Stroke rate per group for the data explorer."""
    allowed = utils.ALL_COLS
    if feature not in allowed:
        raise ValueError(f"unknown feature: {feature}")
    if not config.DATA_PATH.exists():
        raise ValueError("Training dataset CSV is not available on this server; upload a test CSV in Batch upload.")
    d = pd.read_csv(config.DATA_PATH)
    d["bmi"] = pd.to_numeric(d["bmi"], errors="coerce")
    if feature in utils.NUM_COLS:
        d["group"] = pd.cut(d[feature], bins)
        order = d.groupby("group", observed=True)[feature].min().sort_values().index
        d["group"] = d["group"].astype(str)
        order = [str(o) for o in order]
    else:
        d["group"] = d[feature].astype(str)
        order = sorted(d["group"].unique())
    g = d.groupby("group")["stroke"].agg(["mean", "sum", "count"]).reindex(order)
    return [{"group": k, "stroke_rate_pct": round(float(r["mean"]) * 100, 2),
             "stroke_cases": int(r["sum"]), "patients": int(r["count"])} for k, r in g.iterrows()]
