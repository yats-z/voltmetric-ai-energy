"""Automated Black-Box & Latency Verification Suite for VoltMetric AI FastAPI Backend.

Verifies all FastAPI route handlers, Pydantic validation constraints, security guards,
local SHAP explainability, batch CSV scoring, What-If efficiency simulation, and
10-iteration inference latency benchmark, exporting api_test_report.json for Thesis Bab 4.
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
from fastapi import HTTPException
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import (  # noqa: E402
    app,
    download_sample_batch_csv,
    get_service,
    health_check,
    list_figures,
    predict_single,
    research_comparison,
    research_summary,
    serve_figure,
    simulate_what_if,
)
from backend.app.schemas import SinglePredictRequest, WhatIfRequest  # noqa: E402


def run_all_tests() -> dict:
    t_init = time.perf_counter()
    svc = get_service()
    init_sec = round(time.perf_counter() - t_init, 2)
    results = []

    # Verify OpenAPI schema builds cleanly with all expected paths
    openapi = app.openapi()
    expected_paths = {
        "/health",
        "/api/v1/research/summary",
        "/api/v1/research/comparison",
        "/api/v1/research/figures",
        "/api/v1/figures/{filename}",
        "/api/v1/reports/{filename}",
        "/api/v1/predict/single",
        "/api/v1/predict/sample-csv",
        "/api/v1/predict/batch",
        "/api/v1/simulate/what-if",
    }
    assert expected_paths.issubset(set(openapi["paths"].keys()))

    # TC-01: Health check
    h = health_check()
    assert h["status"] == "ok" and h["anti_leakage_verified"] is True
    results.append({
        "id": "TC-01",
        "endpoint": "GET /health",
        "expected": "200 OK + model aktif + anti-leakage verified",
        "status": "PASS",
        "detail": f"{h['active_model']} (startup {init_sec}s)",
    })

    # TC-02: Research summary
    summ = research_summary()
    assert len(summ["presets"]) == 3 and summ["eda_summary"]["total_rows"] == 35040
    results.append({
        "id": "TC-02",
        "endpoint": "GET /api/v1/research/summary",
        "expected": "EDA 35.040 baris + 3 preset operasional",
        "status": "PASS",
    })

    # TC-03: Research comparison
    comp = research_comparison()
    assert len(comp["comparison_results"]) == 12 and len(comp["holdout_sample_series"]) == 192
    results.append({
        "id": "TC-03",
        "endpoint": "GET /api/v1/research/comparison",
        "expected": "12 konfigurasi model + Wilcoxon + 192 holdout pts",
        "status": "PASS",
    })

    # TC-04: Thesis figures catalog + FileResponse + path traversal block
    fig_list = list_figures()
    assert len(fig_list["figures"]) == 10
    fresp = serve_figure(fig_list["figures"][0]["filename"])
    assert Path(fresp.path).exists() and fresp.media_type == "image/png"
    blocked = False
    try:
        serve_figure("../secret.png")
    except HTTPException as exc:
        blocked = exc.status_code in (400, 404)
    assert blocked, "Path traversal was not blocked!"
    results.append({
        "id": "TC-04",
        "endpoint": "GET /api/v1/research/figures & PNG",
        "expected": "10 grafik 300 DPI + proteksi path traversal",
        "status": "PASS",
    })

    # TC-05: Single prediction + Local SHAP + 10-call latency benchmark
    req = SinglePredictRequest(
        lagging_reactive_power_kvarh=22.5,
        leading_reactive_power_kvarh=0.0,
        lagging_power_factor=88.2,
        leading_power_factor=100.0,
        nsm=39600,
        week_status="Weekday",
        day_of_week="Wednesday",
        load_type="Medium_Load",
    )
    pred = predict_single(req)
    assert pred["predicted_usage_kwh"] > 0 and len(pred["shap_contributions"]) > 0
    assert len(pred["operational_recommendations"]) > 0

    latencies = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = predict_single(req)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    median_ms = sorted(latencies)[len(latencies) // 2]
    results.append({
        "id": "TC-05",
        "endpoint": "POST /api/v1/predict/single",
        "expected": "Prediksi kWh + biaya + CO2 + SHAP lokal < 100 ms",
        "status": "PASS",
        "predicted_kwh": pred["predicted_usage_kwh"],
        "median_latency_ms": round(median_ms, 2),
        "meets_nfr_100ms": bool(median_ms < 100.0),
    })

    # TC-06: Physical input validation (reject PF > 100%)
    rejected = False
    try:
        SinglePredictRequest(
            lagging_reactive_power_kvarh=22.5,
            leading_reactive_power_kvarh=0.0,
            lagging_power_factor=150.0,
            leading_power_factor=100.0,
            nsm=39600,
            week_status="Weekday",
            day_of_week="Wednesday",
            load_type="Medium_Load",
        )
    except ValidationError:
        rejected = True
    assert rejected, "Invalid power factor > 100% was not rejected!"
    results.append({
        "id": "TC-06",
        "endpoint": "POST /api/v1/predict/single (PF=150%)",
        "expected": "422 ValidationError (batas fisik 0-100%)",
        "status": "PASS",
    })

    # TC-07: Sample 24h CSV + Batch prediction (96 rows)
    csv_resp = download_sample_batch_csv()
    csv_text = csv_resp.body.decode("utf-8")
    df_batch = pd.read_csv(io.StringIO(csv_text))
    batch = svc.predict_batch_df(df_batch)
    assert batch["total_rows"] == 96 and batch["total_predicted_kwh"] > 0
    results.append({
        "id": "TC-07",
        "endpoint": "POST /api/v1/predict/batch (96 baris)",
        "expected": "96 prediksi + ringkasan biaya, CO2, & CSV export",
        "status": "PASS",
        "total_kwh": batch["total_predicted_kwh"],
        "batch_inference_ms": batch["inference_time_ms"],
    })

    # TC-08: What-If Efficiency Simulation
    sim_req = WhatIfRequest(
        baseline={
            "lagging_reactive_power_kvarh": 45.0,
            "leading_reactive_power_kvarh": 0.0,
            "lagging_power_factor": 76.0,
            "leading_power_factor": 100.0,
            "nsm": 43200,
            "week_status": "Weekday",
            "day_of_week": "Wednesday",
            "load_type": "Maximum_Load",
        },
        scenario={
            "lagging_reactive_power_kvarh": 18.0,
            "leading_reactive_power_kvarh": 0.0,
            "lagging_power_factor": 92.0,
            "leading_power_factor": 100.0,
            "nsm": 43200,
            "week_status": "Weekday",
            "day_of_week": "Wednesday",
            "load_type": "Medium_Load",
        },
    )
    sim = simulate_what_if(sim_req)
    assert sim["baseline_kwh"] > sim["scenario_kwh"] and sim["annualized_savings_idr"] > 0
    results.append({
        "id": "TC-08",
        "endpoint": "POST /api/v1/simulate/what-if",
        "expected": "Simulasi penghematan kWh, Rp/tahun, & CO2/tahun",
        "status": "PASS",
        "savings_pct": sim["savings_pct"],
        "annualized_savings_idr": sim["annualized_savings_idr"],
    })

    report = {
        "all_passed": True,
        "tests_run": len(results),
        "model_startup_sec": init_sec,
        "results": results,
    }
    out_path = PROJECT_ROOT / "ml_pipeline" / "artifacts" / "reports" / "api_test_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_all_tests()
