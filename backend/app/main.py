"""FastAPI application for VoltMetric AI — Industrial Energy Forecasting & Research Analytics."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse

from backend.app.predictor import (
    DEFAULT_CO2_FACTOR_KG_PER_KWH,
    DEFAULT_ELECTRICITY_TARIFF_IDR_PER_KWH,
    FIGURES_DIR,
    PRESET_SCENARIOS,
    REPORTS_DIR,
    EnergyPredictorService,
)
from backend.app.schemas import (
    SinglePredictRequest,
    SinglePredictResponse,
    WhatIfRequest,
    WhatIfResponse,
)

service: EnergyPredictorService | None = None

ALLOWED_REPORTS = {
    "comparison_table.csv": "text/csv",
    "comparison_report.md": "text/markdown",
    "eda_summary.md": "text/markdown",
    "comparison_results.json": "application/json",
    "eda_summary.json": "application/json",
}


def get_service() -> EnergyPredictorService:
    global service
    if service is None:
        service = EnergyPredictorService()
    return service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_service()
    yield


app = FastAPI(
    title="VoltMetric AI — Industrial Energy Forecasting & Research API",
    description=(
        "REST API untuk prediksi konsumsi energi industri (UCI Steel Industry), estimasi biaya & emisi CO2, "
        "penjelasan lokal SHAP, simulasi What-If, dan analitik komparasi 12 konfigurasi model ML."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["System"])
def health_check():
    svc = get_service()
    best = svc.metadata["best_model"]
    return {
        "status": "ok",
        "service": "VoltMetric AI Backend",
        "active_model": best["model_id"],
        "holdout_rmse_kwh": best["rmse"],
        "holdout_r2": best["r2"],
        "anti_leakage_verified": True,
        "dropped_leakage_columns": svc.metadata["leakage_audit"]["dropped_columns"],
    }


@app.get("/api/v1/research/summary", tags=["Research Analytics"])
def research_summary():
    svc = get_service()
    return {
        "eda_summary": svc.eda_summary,
        "best_model": svc.metadata["best_model"],
        "leakage_audit": svc.metadata["leakage_audit"],
        "train_rows": svc.metadata["train_rows"],
        "test_rows": svc.metadata["test_rows"],
        "feature_metadata": svc.get_feature_metadata(),
        "presets": PRESET_SCENARIOS,
        "defaults": {
            "tariff_idr_per_kwh": DEFAULT_ELECTRICITY_TARIFF_IDR_PER_KWH,
            "co2_factor_kg_per_kwh": DEFAULT_CO2_FACTOR_KG_PER_KWH,
        },
    }


@app.get("/api/v1/research/comparison", tags=["Research Analytics"])
def research_comparison():
    svc = get_service()
    return {
        **svc.comparison_report,
        "holdout_sample_series": svc.get_holdout_sample_series(n_points=192),
    }


@app.get("/api/v1/research/figures", tags=["Thesis Artifacts"])
def list_figures():
    svc = get_service()
    return {
        "figures": svc.get_figures_list(),
        "reports": [
            {"filename": name, "url": f"/api/v1/reports/{name}", "mime": mime}
            for name, mime in ALLOWED_REPORTS.items()
            if (REPORTS_DIR / name).exists()
        ],
    }


@app.get("/api/v1/figures/{filename}", tags=["Thesis Artifacts"])
def serve_figure(filename: str):
    if Path(filename).name != filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid figure filename.")
    fpath = (FIGURES_DIR / filename).resolve()
    if fpath.parent != FIGURES_DIR.resolve() or not fpath.exists():
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(fpath, media_type="image/png", filename=filename)


@app.get("/api/v1/reports/{filename}", tags=["Thesis Artifacts"])
def download_report(filename: str):
    if filename not in ALLOWED_REPORTS:
        raise HTTPException(status_code=404, detail="Report not found.")
    fpath = REPORTS_DIR / filename
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Report file missing.")
    return FileResponse(fpath, media_type=ALLOWED_REPORTS[filename], filename=filename)


@app.post("/api/v1/predict/single", response_model=SinglePredictResponse, tags=["Prediction"])
def predict_single(req: SinglePredictRequest):
    svc = get_service()
    return svc.predict_single(
        payload=req.model_dump(),
        tariff_idr_per_kwh=req.tariff_idr_per_kwh,
        co2_factor_kg_per_kwh=req.co2_factor_kg_per_kwh,
    )


@app.get("/api/v1/predict/sample-csv", tags=["Prediction"])
def download_sample_batch_csv():
    svc = get_service()
    csv_text = svc.get_sample_batch_csv(n_rows=96)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="voltmetric_sample_24h.csv"'},
    )


@app.post("/api/v1/predict/batch", tags=["Prediction"])
async def predict_batch(
    file: UploadFile = File(...),
    tariff_idr_per_kwh: float = Query(default=DEFAULT_ELECTRICITY_TARIFF_IDR_PER_KWH, gt=0.0, le=20000.0),
    co2_factor_kg_per_kwh: float = Query(default=DEFAULT_CO2_FACTOR_KG_PER_KWH, gt=0.0, le=5.0),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="File harus berformat .csv")

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="File CSV kosong.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal membaca CSV: {exc}") from exc

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="CSV tidak memiliki baris data.")

    svc = get_service()
    try:
        return svc.predict_batch_df(
            df_raw=df,
            tariff_idr_per_kwh=tariff_idr_per_kwh,
            co2_factor_kg_per_kwh=co2_factor_kg_per_kwh,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/simulate/what-if", response_model=WhatIfResponse, tags=["Simulation"])
def simulate_what_if(req: WhatIfRequest):
    svc = get_service()
    return svc.simulate_what_if(
        baseline=req.baseline.model_dump(),
        scenario=req.scenario.model_dump(),
        tariff_idr_per_kwh=req.tariff_idr_per_kwh,
        co2_factor_kg_per_kwh=req.co2_factor_kg_per_kwh,
        operating_hours_per_day=req.operating_hours_per_day,
        operating_days_per_year=req.operating_days_per_year,
    )
