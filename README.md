# Smart Lead Scoring Engine

AI-powered lead scoring and sales prioritization: predicts conversion probability, explains each score with SHAP, and ranks the daily call list.

**Live demo:** _https://smart-lead-scoring-engine-alchemistdigitalsolution.streamlit.app_

## Business problem and ROI
Sales teams lose time calling low-intent leads while high-intent buyers go cold. This system ranks leads so the best are called first.

Measured on 1,848 held-out leads (base conversion rate 38.5%):

| Tier | Rule | Leads | Actually converted | Action |
|---|---|---|---|---|
| Hot | >= 70% | 545 | **81.8%** | Call immediately |
| Warm | 35% to <70% | 261 | 54.0% | Follow up within 24 hours |
| Cold | < 35% | 1,042 | 12.0% | Email drip |

- Calling only Hot leads (29% of volume) reaches **63% of all conversions**, at 2.1x the average conversion rate.
- Hot + Warm (44% of volume) captures **82% of conversions**.

These are historical test-set results, not a measured revenue uplift. Validate with an A/B test before relying on them.

## Model comparison (held-out test set)
| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | Brier | F1 threshold |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.877 | 0.811 | 0.759 | 0.696 | 0.834 | 0.796 | 0.138 | 0.31 |
| Random Forest | 0.884 | 0.823 | 0.772 | 0.734 | 0.813 | 0.814 | 0.131 | 0.40 |
| **XGBoost (selected)** | **0.890** | **0.833** | **0.776** | 0.739 | 0.817 | 0.818 | 0.128 | 0.38 |

XGBoost confusion matrix: TN 930, FP 206, FN 130, TP 582.

![ROC](reports/roc_curve.png)
![PR](reports/pr_curve.png)
![Confusion matrix](reports/confusion_matrix.png)

## Method
- **Data:** X Education Lead Scoring dataset (Kaggle), 9,240 leads, in `data/Leads.csv`.
- **Split:** stratified 80/20. Model selection (5-fold CV PR-AUC), calibration and F1 thresholds use training data only.
- **Pipeline:** Scikit-Learn `Pipeline` + `ColumnTransformer`: median imputation and scaling for numbers; "unknown" imputation and one-hot encoding (rare levels grouped) for categories. All fitted inside each fold.
- **Imbalance:** class weights (`class_weight="balanced"`, `scale_pos_weight`), followed by Platt calibration so the 35% and 70% tier cut-offs apply to realistic probabilities.
- **Engineered features:** Engagement Intensity, Time Per Visit, High-Intent Activity flag, High-Intent Source flag, Has Web Activity flag.
- **Explainability:** SHAP TreeExplainer; one-hot values are summed back to the original feature. Top 3 are the largest effects in either direction. Impacts are in model log-odds units.

## Limitations
- `Tags`, `Lead Quality`, `Lead Profile`, `Asymmetrique` scores and `Last Notable Activity` are excluded to avoid leakage.
- The dataset has no timestamps, so there is no true recency feature; activity flags stand in for it. `Last Activity` may also be recorded after some sales contact. Without that column (and so without the activity flag), an XGBoost check without class weights still reached ROC-AUC 0.866 and PR-AUC 0.805.
- The data comes from an education company. Retrain on your own CRM data before using it for real estate, solar or other B2B sales.

## Setup and run
Requires Python 3.12 or newer (tested on 3.13).

```bash
pip install -r requirements.txt
python -m src.train               # optional: a trained model is included
streamlit run app.py              # UI at http://localhost:8501
uvicorn api.main:app --reload     # API docs at http://localhost:8000/docs
```

Tests: `pip install -r requirements-dev.txt && python -m pytest`

### Docker
```bash
docker build -t lead-scoring .
docker run -p 8501:8501 lead-scoring                                                  # UI
docker run -p 8000:8000 lead-scoring uvicorn api.main:app --host 0.0.0.0 --port 8000  # API
```

### Deploy on Streamlit Community Cloud
Go to share.streamlit.io, create an app from this repository, set the main file to `app.py`, and choose Python 3.13 under Advanced settings.

## API
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"TotalVisits":5,"Total Time Spent on Website":1500,"Lead Source":"Reference","Last Activity":"SMS Sent"}'

curl -X POST http://localhost:8000/predict-batch -F "file=@data/sample_leads.csv" -o prioritized.csv
```

## Structure
```
app.py            Streamlit UI (simulator, sales queue, analytics)
api/main.py       FastAPI endpoints
src/              features, training, scoring + SHAP
notebooks/        EDA and training notebook
models/           saved model
data/             dataset and sample upload file (held-out leads)
reports/          metrics and charts
tests/            smoke tests
```
