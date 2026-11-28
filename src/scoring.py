"""Load the saved model; score, tier and explain leads."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.features import CATEGORICAL_RAW, NUMERIC, RAW_COLUMNS, clean, engineer

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "lead_model.joblib"
HOT, WARM = 0.70, 0.35
ACTIONS = {
    "Hot": "Call immediately. Assign to a senior rep and offer a demo or enrolment discussion today.",
    "Warm": "Follow up within 24 hours: send a tailored nurture message, then schedule a call.",
    "Cold": "Low priority: add to the email drip and re-score after new activity.",
}
LABELS = {
    "TotalVisits": "Website visits",
    "Total Time Spent on Website": "Time on website (seconds)",
    "Page Views Per Visit": "Pages per visit",
    "Engagement Intensity": "Engagement intensity",
    "Time Per Visit": "Seconds per visit",
    "High Intent Activity": "High-intent recent activity",
    "High Intent Source": "High-intent source",
    "Has Web Activity": "Has website activity",
    "What is your current occupation": "Occupation",
    "A free copy of Mastering The Interview": "Requested free guide",
}


def tier_for(p: float) -> str:
    return "Hot" if p >= HOT else "Warm" if p >= WARM else "Cold"


@lru_cache(maxsize=1)
def load():
    bundle = joblib.load(MODEL_PATH)
    if bundle["model_name"] == "XGBoost":
        model = XGBClassifier()
        model.load_model(MODEL_PATH.with_name("xgb_model.json"))
        bundle["pipeline"].steps[-1] = ("model", model)
    model = bundle["pipeline"].named_steps["model"]
    if bundle["model_name"] == "Logistic Regression":
        bundle["explainer"] = shap.LinearExplainer(model, bundle["background"])
    else:
        bundle["explainer"] = shap.TreeExplainer(model)
    return bundle


def predict_proba(df: pd.DataFrame) -> np.ndarray:
    bundle = load()
    raw = np.clip(bundle["pipeline"].predict_proba(df)[:, 1], 1e-6, 1 - 1e-6)
    return bundle["calibrator"].predict_proba(np.log(raw / (1 - raw)).reshape(-1, 1))[:, 1]


def _source_column(name: str) -> str:
    """Map a transformed column (e.g. cat__City_mumbai) back to its original feature."""
    kind, rest = name.split("__", 1)
    if kind == "num":
        return rest
    return next(c for c in CATEGORICAL_RAW if rest.startswith(c + "_"))


def _describe(feature: str, value) -> str:
    label = LABELS.get(feature, feature)
    if pd.isna(value):
        return f"{label}: not provided"
    if feature in ("High Intent Activity", "High Intent Source", "Has Web Activity"):
        return f"{label}: {'yes' if value else 'no'}"
    if feature in NUMERIC:
        return f"{label}: {value:,.1f}".removesuffix(".0")
    return f"{label}: {str(value).title()}"


def explain(df: pd.DataFrame, top: int = 3) -> list[list[dict]]:
    """Top SHAP contributions per lead, with one-hot columns summed per original feature."""
    bundle = load()
    pipe = bundle["pipeline"]
    values = bundle["explainer"].shap_values(pipe[:-1].transform(df))
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    sources = [_source_column(n) for n in pipe.named_steps["preprocess"].get_feature_names_out()]
    grouped = pd.DataFrame(values, columns=sources).T.groupby(level=0).sum().T
    shown = engineer(df).reset_index(drop=True)
    reasons = []
    for i, row in grouped.iterrows():
        order = row.abs().sort_values(ascending=False).head(top).index
        reasons.append([{
            "reason": _describe(f, shown.at[i, f]),
            "effect": "raises" if row[f] > 0 else "lowers",
            "impact": round(float(row[f]), 4),
        } for f in order])
    return reasons


def score_one(lead: dict) -> dict:
    df = pd.DataFrame([lead])
    p = float(predict_proba(df)[0])
    tier = tier_for(p)
    return {"conversion_probability": round(p, 4), "tier": tier,
            "top_reasons": explain(df)[0], "next_best_action": ACTIONS[tier]}


def score_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Score a table of raw leads and rank from most to least likely to convert."""
    if df.empty:
        raise ValueError("The CSV has no rows.")
    df = df.reset_index(drop=True)
    missing = [c for c in RAW_COLUMNS if c not in df]
    if len(missing) > len(RAW_COLUMNS) / 2 or clean(df).isna().all().all():
        raise ValueError("CSV does not look like lead data. Missing columns: " + ", ".join(missing))
    p = predict_proba(df)
    reasons = explain(df)
    out = df.drop(columns=["Converted"], errors="ignore").copy()
    tiers = [tier_for(v) for v in p]
    scored = pd.DataFrame({
        "Conversion Probability": p.round(4),
        "Tier": tiers,
        **{f"Reason {k + 1}": [f"{r[k]['reason']} ({r[k]['effect']} score)" for r in reasons]
           for k in range(3)},
        "Next Best Action": [ACTIONS[t] for t in tiers],
    })
    out = pd.concat([scored, out.drop(columns=scored.columns, errors="ignore")], axis=1)
    out = out.sort_values("Conversion Probability", ascending=False, kind="stable")
    out.insert(0, "Rank", range(1, len(out) + 1))
    return out.reset_index(drop=True)


def to_safe_csv(df: pd.DataFrame) -> str:
    """CSV export that stops spreadsheet apps executing cell text as formulas."""
    safe = df.map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v)
    return safe.to_csv(index=False)
