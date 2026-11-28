"""FastAPI backend.  Run: uvicorn api.main:app --reload"""
import io

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from src.scoring import load, score_batch, score_one, to_safe_csv

MAX_BYTES = 5 * 1024 * 1024
app = FastAPI(title="Smart Lead Scoring API", version="1.0")


class Lead(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    total_visits: float | None = Field(None, ge=0, alias="TotalVisits")
    time_on_website: float | None = Field(None, ge=0, alias="Total Time Spent on Website")
    page_views_per_visit: float | None = Field(None, ge=0, alias="Page Views Per Visit")
    lead_origin: str | None = Field(None, alias="Lead Origin")
    lead_source: str | None = Field(None, alias="Lead Source")
    last_activity: str | None = Field(None, alias="Last Activity")
    country: str | None = Field(None, alias="Country")
    city: str | None = Field(None, alias="City")
    occupation: str | None = Field(None, alias="What is your current occupation")
    specialization: str | None = Field(None, alias="Specialization")
    do_not_email: str | None = Field(None, alias="Do Not Email")
    free_guide: str | None = Field(None, alias="A free copy of Mastering The Interview")


@app.get("/health")
def health():
    return {"status": "ok", "model": load()["model_name"]}


@app.post("/predict")
def predict(lead: Lead):
    data = lead.model_dump(by_alias=True, exclude_none=True)
    if not data:
        raise HTTPException(422, "Provide at least one lead field.")
    return score_one(data)


@app.post("/predict-batch")
def predict_batch(file: UploadFile = File(...)):
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 5 MB.")
    try:
        result = score_batch(pd.read_csv(io.BytesIO(content)))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(400, f"Could not score this CSV: {exc}")
    return Response(to_safe_csv(result), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=prioritized_leads.csv"})
