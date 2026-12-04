"""All the model logic lives here, with no web framework imports, so it can be tested on its own."""
import importlib.util
import logging

import joblib
import numpy as np
import pandas as pd

import utils
from backend import config

log = logging.getLogger("stroke.service")

WHATIF_RANGES = {
    "age": np.arange(1, 101, 2),
    "avg_glucose_level": np.arange(50, 301, 5),
    "bmi": np.arange(10, 60.5, 1),
}


class ModelService:
    def __init__(self, path=config.MODEL_PATH):
        self.bundle = joblib.load(path)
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


# ------------------------------------------------------- dataset summaries
def stroke_rate_by(feature, bins=8):
    """Stroke rate per group for the data explorer."""
    allowed = utils.ALL_COLS
    if feature not in allowed:
        raise ValueError(f"unknown feature: {feature}")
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
