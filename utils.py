"""Helper functions shared by the notebook and the Streamlit app."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score

NUM_COLS = ["age", "avg_glucose_level", "bmi"]
CAT_COLS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
BIN_COLS = ["hypertension", "heart_disease"]
ALL_COLS = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type",
            "Residence_type", "avg_glucose_level", "bmi", "smoking_status"]

TREE_MODELS = ("Random Forest", "XGBoost", "Decision Tree")


def get_feature_names(prep):
    """Column names after the ColumnTransformer (one-hot columns get expanded)."""
    names = []
    for name, trans, cols in prep.transformers_:
        if name == "num":
            names += list(cols)
        elif name == "cat":
            names += list(trans.get_feature_names_out(cols))
        elif name == "bin":
            names += list(cols)
    return names


def choose_threshold(y_true, proba, min_acc=0.87):
    """Highest-recall threshold that still keeps accuracy >= min_acc.
    Meant to be used on out-of-fold training predictions, not on the test set.
    If nothing reaches min_acc we fall back to the best F2 score."""
    rows = []
    for t in np.linspace(0.05, 0.95, 91):
        pred = (proba >= t).astype(int)
        rec = recall_score(y_true, pred)
        prec = precision_score(y_true, pred, zero_division=0)
        f2 = 0.0 if (4 * prec + rec) == 0 else 5 * prec * rec / (4 * prec + rec)
        rows.append((t, accuracy_score(y_true, pred), rec, f2))
    ok = [r for r in rows if r[1] >= min_acc]
    best = max(ok, key=lambda r: (r[2], r[1])) if ok else max(rows, key=lambda r: r[3])
    return round(float(best[0]), 2), bool(ok)


def shap_values(model_name, pipe, X_raw, background_raw):
    """SHAP values for the stroke class. Returns (feature_names, values, transformed X)."""
    import shap
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    names = get_feature_names(prep)
    X = pd.DataFrame(prep.transform(X_raw), columns=names)
    bg = pd.DataFrame(prep.transform(background_raw), columns=names)

    if model_name in TREE_MODELS:
        sv = shap.TreeExplainer(clf).shap_values(X)
    elif model_name == "Logistic Regression":
        sv = shap.LinearExplainer(clf, bg).shap_values(X)
    else:  # SVM: no fast exact explainer, fall back to the slow model-agnostic one
        predict = lambda d: clf.predict_proba(d)[:, 1]
        sv = shap.KernelExplainer(predict, shap.kmeans(bg, 10)).shap_values(X, nsamples=200)

    if isinstance(sv, list):          # older shap: one array per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # newer shap: (rows, features, classes)
        sv = sv[:, :, 1]
    return names, sv, X


def explain_row(bundle, row_df):
    """SHAP contributions for one patient as a Series (None if shap isn't installed)."""
    try:
        names, sv, _ = shap_values(bundle["model_name"], bundle["pipeline"], row_df, bundle["background"])
    except ImportError:
        return None
    return pd.Series(sv[0], index=names)


def risk_band(p, thr):
    if p >= thr:
        return "HIGH"
    return "MEDIUM" if p >= thr * 0.6 else "LOW"


def predict_one(bundle, row_df):
    p = float(bundle["pipeline"].predict_proba(row_df)[:, 1][0])
    return p, risk_band(p, bundle["threshold"])
