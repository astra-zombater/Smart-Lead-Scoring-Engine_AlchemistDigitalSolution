"""Train, compare and save the lead scoring model.  Run: python -m src.train"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.features import CATEGORICAL_RAW, NUMERIC, engineer
from src.scoring import tier_for

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def build_pipeline(model):
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=20, sparse_output=False))]),
         CATEGORICAL_RAW),
    ])
    return Pipeline([("features", FunctionTransformer(engineer)),
                     ("preprocess", preprocess), ("model", model)])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def save_bundle(bundle):
    """Save the model. XGBoost goes in its own JSON format, which is portable across
    operating systems; pickled boosters are not reliably so."""
    pipe = bundle["pipeline"]
    model = pipe.named_steps["model"]
    if isinstance(model, XGBClassifier):
        model.save_model(ROOT / "models" / "xgb_model.json")
        pipe = Pipeline(pipe.steps[:-1] + [("model", "passthrough")])
    joblib.dump({**bundle, "pipeline": pipe}, ROOT / "models" / "lead_model.joblib", compress=3)


def main():
    df = pd.read_csv(ROOT / "data" / "Leads.csv")
    y = df["Converted"].astype(int)
    X = df.drop(columns=["Converted"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=4, class_weight="balanced",
            random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=2.0, scale_pos_weight=ratio,
            eval_metric="logloss", random_state=SEED, n_jobs=4),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = [], {}
    for name, model in models.items():
        pipe = build_pipeline(model)
        # Out-of-fold predictions on TRAIN drive calibration, threshold and model choice.
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        calibrator = LogisticRegression(C=1e6).fit(logit(oof).reshape(-1, 1), y_train)
        cal_oof = calibrator.predict_proba(logit(oof).reshape(-1, 1))[:, 1]
        prec, rec, thr = precision_recall_curve(y_train, cal_oof)
        f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
        threshold = float(thr[np.argmax(f1s)])

        pipe.fit(X_train, y_train)
        raw = pipe.predict_proba(X_test)[:, 1]
        p = calibrator.predict_proba(logit(raw).reshape(-1, 1))[:, 1]
        pred = (p >= threshold).astype(int)
        results.append({
            "Model": name,
            "CV PR-AUC": average_precision_score(y_train, oof),
            "ROC-AUC": roc_auc_score(y_test, p),
            "PR-AUC": average_precision_score(y_test, p),
            "F1": f1_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "Accuracy": accuracy_score(y_test, pred),
            "Brier": brier_score_loss(y_test, p),
            "Threshold": threshold,
        })
        fitted[name] = (pipe, calibrator, p, pred)

    table = pd.DataFrame(results)
    best = table.loc[table["CV PR-AUC"].idxmax(), "Model"]
    pipe, calibrator, p, pred = fitted[best]
    print(table.round(4).to_string(index=False))
    print("Selected:", best)

    tiers = pd.DataFrame({"Tier": [tier_for(v) for v in p], "Converted": y_test.values})
    tier_stats = (tiers.groupby("Tier")["Converted"].agg(["count", "sum", "mean"])
                  .reindex(["Hot", "Warm", "Cold"]))
    print(tier_stats)
    print(confusion_matrix(y_test, pred))

    # Background sample for SHAP (needed by the linear explainer).
    background = pipe[:-1].transform(X_train.sample(200, random_state=SEED))
    save_bundle({"pipeline": pipe, "calibrator": calibrator, "model_name": best,
                 "background": background})
    table.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    tier_stats.to_csv(ROOT / "reports" / "tier_performance.csv")
    (ROOT / "reports" / "summary.json").write_text(json.dumps({
        "best_model": best, "rows": len(df), "test_rows": len(y_test),
        "conversion_rate": float(y.mean()),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist()}, indent=2))
    # Held-out leads (never used in training) for the batch upload demo.
    X_test.to_csv(ROOT / "data" / "sample_leads.csv", index=False)

    for display, filename in [(RocCurveDisplay, "roc_curve.png"),
                              (PrecisionRecallDisplay, "pr_curve.png")]:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for name, (_, _, prob, _) in fitted.items():
            display.from_predictions(y_test, prob, name=name, ax=ax)
        ax.set_title(filename.split("_")[0].upper() + " curve (test set)")
        fig.tight_layout()
        fig.savefig(ROOT / "reports" / filename, dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Not converted", "Converted"], cmap="Blues", ax=ax)
    ax.set_title(f"{best} (test set)")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
