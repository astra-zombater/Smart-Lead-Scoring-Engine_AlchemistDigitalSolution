"""Input cleaning and domain feature engineering (stateless, so no leakage)."""
import numpy as np
import pandas as pd

NUMERIC_RAW = ["TotalVisits", "Total Time Spent on Website", "Page Views Per Visit"]
CATEGORICAL_RAW = [
    "Lead Origin", "Lead Source", "Last Activity", "Country", "City",
    "What is your current occupation", "Specialization",
    "Do Not Email", "A free copy of Mastering The Interview",
]
RAW_COLUMNS = NUMERIC_RAW + CATEGORICAL_RAW

HIGH_INTENT_SOURCES = {"reference", "welingak website", "referral sites"}
HIGH_INTENT_ACTIVITIES = {"sms sent", "had a phone conversation", "email link clicked"}
ENGINEERED_NUMERIC = [
    "Engagement Intensity", "Time Per Visit", "High Intent Activity",
    "High Intent Source", "Has Web Activity",
]
NUMERIC = NUMERIC_RAW + ENGINEERED_NUMERIC


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return exactly the model input columns; absent or invalid values become NaN."""
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC_RAW:
        values = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
        out[col] = values
        out[col] = out[col].astype(float).replace([np.inf, -np.inf], np.nan)
        out.loc[out[col] < 0, col] = np.nan
    for col in CATEGORICAL_RAW:
        if col in df:
            s = df[col].astype("object")
            s = s.where(s.isna(), s.astype(str).str.strip().str.lower())
            out[col] = s.where(~s.isin(["select", "", "nan", "none"]), np.nan)
        else:
            out[col] = np.nan
        out[col] = out[col].astype("object")
    return out


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw leads and add domain features. Used as the first pipeline step."""
    X = clean(df)
    visits = X["TotalVisits"]
    seconds = X["Total Time Spent on Website"]
    pages = X["Page Views Per Visit"]
    X["Engagement Intensity"] = np.log1p(seconds) * np.log1p(pages)
    X["Time Per Visit"] = seconds / visits.clip(lower=1)
    X["High Intent Activity"] = X["Last Activity"].isin(HIGH_INTENT_ACTIVITIES).astype(float)
    X["High Intent Source"] = (
        X["Lead Source"].isin(HIGH_INTENT_SOURCES) | (X["Lead Origin"] == "lead add form")
    ).astype(float)
    X["Has Web Activity"] = ((visits.fillna(0) > 0) | (seconds.fillna(0) > 0)).astype(float)
    return X
