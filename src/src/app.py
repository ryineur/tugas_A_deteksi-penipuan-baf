import os
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

API_KEY = os.getenv("API_KEY", "kunci-statis-kelas-mlops")
ACCESS_PASSWORD = os.getenv("ACCESS_PASSWORD", "123")
MODEL_PATH = os.getenv("MODEL_PATH", "models/fraud_model.joblib")

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
default_threshold = float(bundle["threshold"])
feature_cols = bundle["feature_cols"]
cat_cols = bundle.get("cat_cols", [])
categories_map = bundle.get("categories", {})
dropped_cols = set(bundle.get("dropped_cols", []))


class PredictRequest(BaseModel):
    sum_of_features: float | None = Field(
        default=None,
        description="Jumlah/ringkasan fitur input (opsional)",
    )
    features: dict[str, Any] = Field(
        default_factory=dict,
        description="Fitur input pengajuan rekening (bisa sebagian fitur, misal 12 atau 30)",
    )
    threshold: float | None = Field(
        default=None,
        description="Threshold opsional agar hasil prediksi dapat disesuaikan (adjustable)",
    )


def verify_access(
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
    x_access_password: str | None = Header(default=None, alias="x-access-password"),
    password: str | None = Query(default=None),
) -> None:
    pwd = x_access_password or password
    if pwd != ACCESS_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid access password (expected 123)")
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid x-api-key")


def prepare_payload(req: PredictRequest) -> pd.DataFrame:
    df = pd.DataFrame([req.features]) if req.features else pd.DataFrame([{}])
    df = df.drop(columns=[c for c in dropped_cols if c in df.columns], errors="ignore")
    df = df.reindex(columns=feature_cols, fill_value=np.nan)

    if not req.features and req.sum_of_features is not None:
        num_cols = [
            c for c in feature_cols if c not in cat_cols and not c.endswith("_missing")
        ]
        if num_cols:
            df[num_cols] = float(req.sum_of_features) / len(num_cols)

    for col in feature_cols:
        if col.endswith("_missing") or col in cat_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            neg_mask = df[col].notna() & (df[col] < 0)
            if neg_mask.any():
                miss_col = f"{col}_missing"
                if miss_col in df.columns:
                    df.loc[neg_mask, miss_col] = 1
                df.loc[neg_mask, col] = np.nan

    for col in cat_cols:
        if col in df.columns and col in categories_map:
            df[col] = pd.Categorical(df[col], categories=categories_map[col])

    return df


app = FastAPI(title="Fraud Detection Service")


@app.get("/")
def root(
    password: str | None = Query(default=None),
    x_access_password: str | None = Header(default=None, alias="x-access-password"),
) -> dict[str, Any]:
    pwd = x_access_password or password
    if pwd != ACCESS_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid access password (expected 123)")
    return {
        "status": "ok",
        "docs": "/docs",
        "predict_endpoint": "/predict",
        "default_threshold": default_threshold,
    }


@app.post("/predict", dependencies=[Depends(verify_access)])
def predict(req: PredictRequest) -> dict[str, Any]:
    X_in = prepare_payload(req)
    score = float(model.predict_proba(X_in)[:, 1][0])
    active_threshold = (
        float(req.threshold) if req.threshold is not None else default_threshold
    )
    return {
        "model_name": bundle.get("model_name", "fraud-lgbm"),
        "model_version": bundle.get("model_version", "v1.0"),
        "fraud_score": score,
        "is_fraud": bool(score >= active_threshold),
        "threshold": active_threshold,
    }
