"""ML Model & SHAP Predictor Service loading artifacts exported by ml_pipeline."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

# Ensure ml_pipeline/src is importable when running backend from project root or backend/
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ML_PIPELINE_DIR = PROJECT_ROOT / "ml_pipeline"
if str(ML_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_PIPELINE_DIR))

from src.config import (  # noqa: E402
    DEFAULT_CO2_FACTOR_KG_PER_KWH,
    DEFAULT_ELECTRICITY_TARIFF_IDR_PER_KWH,
    FEATURE_METADATA,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    UCI_DATASET_CO2_FACTOR_TON_PER_KWH,
)
from src.preprocessing import add_engineered_features  # noqa: E402

FEATURE_LABELS = {
    "Lagging_Current_Reactive.Power_kVarh": "Lagging Reactive Power (kVarh)",
    "Leading_Current_Reactive_Power_kVarh": "Leading Reactive Power (kVarh)",
    "Lagging_Current_Power_Factor": "Lagging Power Factor (%)",
    "Leading_Current_Power_Factor": "Leading Power Factor (%)",
    "NSM": "Jam Operasional (NSM)",
    "Load_Type_Light_Load": "Load Type: Light Load",
    "Load_Type_Medium_Load": "Load Type: Medium Load",
    "Load_Type_Maximum_Load": "Load Type: Maximum Load",
    "WeekStatus_Weekday": "Status Hari: Weekday",
    "WeekStatus_Weekend": "Status Hari: Weekend",
    "Day_of_week_Monday": "Hari: Senin",
    "Day_of_week_Tuesday": "Hari: Selasa",
    "Day_of_week_Wednesday": "Hari: Rabu",
    "Day_of_week_Thursday": "Hari: Kamis",
    "Day_of_week_Friday": "Hari: Jumat",
    "Day_of_week_Saturday": "Hari: Sabtu",
    "Day_of_week_Sunday": "Hari: Minggu",
}

PRESET_SCENARIOS = [
    {
        "id": "light_weekend",
        "name": "Beban Ringan (Standby / Akhir Pekan)",
        "description": "Operasi malam / akhir pekan dengan daya reaktif rendah dan faktor daya tinggi.",
        "payload": {
            "lagging_reactive_power_kvarh": 3.2,
            "leading_reactive_power_kvarh": 0.0,
            "lagging_power_factor": 86.5,
            "leading_power_factor": 100.0,
            "nsm": 10800,
            "week_status": "Weekend",
            "day_of_week": "Sunday",
            "load_type": "Light_Load",
        },
    },
    {
        "id": "medium_shift",
        "name": "Beban Menengah (Shift Produksi Normal)",
        "description": "Produksi reguler hari kerja dengan faktor daya menengah.",
        "payload": {
            "lagging_reactive_power_kvarh": 22.5,
            "leading_reactive_power_kvarh": 0.0,
            "lagging_power_factor": 88.2,
            "leading_power_factor": 100.0,
            "nsm": 39600,
            "week_status": "Weekday",
            "day_of_week": "Wednesday",
            "load_type": "Medium_Load",
        },
    },
    {
        "id": "peak_furnace",
        "name": "Beban Puncak (Peak Production / Heavy Furnace)",
        "description": "Beban maksimum jam sibuk dengan daya reaktif lagging sangat tinggi.",
        "payload": {
            "lagging_reactive_power_kvarh": 62.4,
            "leading_reactive_power_kvarh": 0.0,
            "lagging_power_factor": 81.5,
            "leading_power_factor": 100.0,
            "nsm": 50400,
            "week_status": "Weekday",
            "day_of_week": "Thursday",
            "load_type": "Maximum_Load",
        },
    },
]

FIGURE_CATALOG = [
    {
        "filename": "eda_01_target_distribution_and_load_type.png",
        "title": "Distribusi Konsumsi Energi & Boxplot Load Type",
        "chapter": "Bab 4.1 — EDA",
        "category": "EDA",
    },
    {
        "filename": "eda_02_leakage_audit_co2_vs_usage.png",
        "title": "Audit Anti-Data Leakage: Korelasi CO2(tCO2) vs Usage_kWh (r = 0.9882)",
        "chapter": "Bab 4.1 — EDA",
        "category": "EDA",
    },
    {
        "filename": "eda_03_temporal_load_profile.png",
        "title": "Profil Beban 24 Jam (Weekday vs Weekend) & Chronological Split 80/20",
        "chapter": "Bab 4.1 — EDA",
        "category": "EDA",
    },
    {
        "filename": "eda_04_correlation_heatmap.png",
        "title": "Matriks Korelasi Fitur Numerik (Bebas Kebocoran Data)",
        "chapter": "Bab 4.1 — EDA",
        "category": "EDA",
    },
    {
        "filename": "exp_01_model_comparison_rmse_r2.png",
        "title": "Komparasi Holdout RMSE & R² (6 Algoritma × 2 Skenario)",
        "chapter": "Bab 4.2 — Komparasi",
        "category": "Experiment",
    },
    {
        "filename": "exp_02_actual_vs_predicted_best.png",
        "title": "Actual vs Predicted & Kurva Beban 5 Hari Holdout (Model Terbaik)",
        "chapter": "Bab 4.2 — Komparasi",
        "category": "Experiment",
    },
    {
        "filename": "exp_03_residual_analysis.png",
        "title": "Analisis Distribusi Residual & Sebaran Residual per Load Type",
        "chapter": "Bab 4.2 — Komparasi",
        "category": "Experiment",
    },
    {
        "filename": "exp_04_accuracy_vs_latency_tradeoff.png",
        "title": "Trade-Off Deployment: Akurasi (RMSE) vs Latensi Inferensi & Ukuran Model",
        "chapter": "Bab 4.3 — Deployment",
        "category": "Experiment",
    },
    {
        "filename": "exp_05_global_shap_importance.png",
        "title": "Explainable AI: Global Feature Importance & SHAP Summary Plot",
        "chapter": "Bab 4.3 — Explainability",
        "category": "XAI",
    },
    {
        "filename": "exp_06_wilcoxon_scenario_impact.png",
        "title": "Uji Statistik Wilcoxon Signed-Rank: Dampak Feature Engineering & Optuna",
        "chapter": "Bab 4.2 — Uji Statistik",
        "category": "Statistics",
    },
]


class EnergyPredictorService:
    """Singleton service managing the trained ML pipeline, TreeExplainer, and research reports."""

    def __init__(self) -> None:
        self.model_path = MODELS_DIR / "best_model.joblib"
        self.metadata_path = MODELS_DIR / "best_model_metadata.json"
        self.eda_path = REPORTS_DIR / "eda_summary.json"
        self.comparison_path = REPORTS_DIR / "comparison_results.json"
        self.holdout_preds_path = REPORTS_DIR / "holdout_predictions.parquet"

        if not self.model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {self.model_path}")

        self.pipeline = joblib.load(self.model_path)
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.eda_summary = json.loads(self.eda_path.read_text(encoding="utf-8"))
        self.comparison_report = json.loads(self.comparison_path.read_text(encoding="utf-8"))

        self.model_id: str = self.metadata["best_model"]["model_id"]
        self.uses_engineered: bool = bool(self.metadata["uses_engineered_features"])
        self.model_feature_columns: list[str] = list(self.metadata["model_feature_columns"])

        # Prepare TreeExplainer for fast local SHAP per single request
        self._prep = self.pipeline.named_steps["prep"]
        self._estimator = self.pipeline.named_steps["model"]
        # Single-thread inference avoids threadpool overhead & Windows ASGI deadlock on single rows
        if hasattr(self._estimator, "n_jobs"):
            self._estimator.n_jobs = 1
        self._feature_names = list(self._prep.get_feature_names_out())
        self._explainer = shap.TreeExplainer(self._estimator)
        self._base_value = float(np.ravel(self._explainer.expected_value)[0])

    def _to_dataframe(self, payload: dict[str, Any]) -> pd.DataFrame:
        row = {
            "Lagging_Current_Reactive.Power_kVarh": float(payload["lagging_reactive_power_kvarh"]),
            "Leading_Current_Reactive_Power_kVarh": float(payload["leading_reactive_power_kvarh"]),
            "Lagging_Current_Power_Factor": float(payload["lagging_power_factor"]),
            "Leading_Current_Power_Factor": float(payload["leading_power_factor"]),
            "NSM": int(payload["nsm"]),
            "WeekStatus": str(payload["week_status"]),
            "Day_of_week": str(payload["day_of_week"]),
            "Load_Type": str(payload["load_type"]),
        }
        df = pd.DataFrame([row])
        if self.uses_engineered:
            df = add_engineered_features(df)
        return df[self.model_feature_columns]

    @staticmethod
    def classify_severity(kwh: float) -> str:
        if kwh < 15.0:
            return "Low"
        if kwh < 45.0:
            return "Moderate"
        if kwh < 85.0:
            return "High"
        return "Peak"

    @staticmethod
    def build_recommendations(payload: dict[str, Any], pred_kwh: float) -> list[str]:
        recs: list[str] = []
        lag_pf = float(payload["lagging_power_factor"])
        lag_q = float(payload["lagging_reactive_power_kvarh"])
        nsm = int(payload["nsm"])
        hour = nsm / 3600.0
        week_status = str(payload["week_status"])

        if lag_pf < 85.0 and lag_q > 10.0:
            recs.append(
                f"Faktor daya lagging ({lag_pf:.1f}%) di bawah ambang ideal industri (≥85%). "
                "Aktifkan/kalibrasi capacitor bank untuk menekan daya reaktif dan menghindari denda kVarh."
            )
        if pred_kwh >= 85.0 and week_status == "Weekday" and 8.0 <= hour <= 18.0:
            recs.append(
                "Beban berada pada kategori Peak saat jam sibuk (08:00–18:00). Pertimbangkan load shifting "
                "proses non-kritis ke jam luar beban puncak (LWBP) untuk menekan biaya puncak."
            )
        if lag_q > 40.0:
            recs.append(
                f"Daya reaktif lagging tinggi ({lag_q:.1f} kVarh) menjadi pendorong utama konsumsi energi. "
                "Periksa beban motor induksi/tungku listrik yang beroperasi paralel."
            )
        if not recs:
            recs.append(
                "Profil kelistrikan berada pada kondisi operasi normal/efisien. Pertahankan faktor daya ≥85% "
                "dan lanjutkan pemantauan berkala tiap 15 menit."
            )
        return recs

    def predict_single(
        self,
        payload: dict[str, Any],
        tariff_idr_per_kwh: float = DEFAULT_ELECTRICITY_TARIFF_IDR_PER_KWH,
        co2_factor_kg_per_kwh: float = DEFAULT_CO2_FACTOR_KG_PER_KWH,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        df_feat = self._to_dataframe(payload)
        pred_kwh = float(max(0.0, self.pipeline.predict(df_feat)[0]))

        # Local SHAP explanation (approximate=True keeps path-dependent additivity at <15ms on deep RF)
        X_trans = self._prep.transform(df_feat)
        shap_vals = np.asarray(
            self._explainer.shap_values(X_trans, approximate=True), dtype=float
        ).ravel()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        contributions = []
        for fname, val, sv in zip(self._feature_names, X_trans[0], shap_vals):
            direction = "increase" if sv > 0.01 else ("decrease" if sv < -0.01 else "neutral")
            contributions.append({
                "feature": fname,
                "feature_label": FEATURE_LABELS.get(fname, fname),
                "input_value": round(float(val), 4),
                "shap_value_kwh": round(float(sv), 4),
                "direction": direction,
            })
        contributions.sort(key=lambda c: abs(c["shap_value_kwh"]), reverse=True)

        cost_idr = pred_kwh * tariff_idr_per_kwh
        co2_kg = pred_kwh * co2_factor_kg_per_kwh
        co2_ton_uci = pred_kwh * UCI_DATASET_CO2_FACTOR_TON_PER_KWH

        return {
            "model_id": self.model_id,
            "predicted_usage_kwh": round(pred_kwh, 4),
            "load_severity": self.classify_severity(pred_kwh),
            "estimated_cost_idr": round(cost_idr, 2),
            "projected_hourly_cost_idr": round(cost_idr * 4.0, 2),
            "estimated_co2_kg": round(co2_kg, 4),
            "estimated_co2_ton_uci": round(co2_ton_uci, 6),
            "inference_time_ms": round(elapsed_ms, 3),
            "shap_base_value_kwh": round(self._base_value, 4),
            "shap_contributions": contributions[:8],
            "operational_recommendations": self.build_recommendations(payload, pred_kwh),
        }

    def predict_batch_df(
        self,
        df_raw: pd.DataFrame,
        tariff_idr_per_kwh: float = DEFAULT_ELECTRICITY_TARIFF_IDR_PER_KWH,
        co2_factor_kg_per_kwh: float = DEFAULT_CO2_FACTOR_KG_PER_KWH,
    ) -> dict[str, Any]:
        required = [
            "Lagging_Current_Reactive.Power_kVarh",
            "Leading_Current_Reactive_Power_kVarh",
            "Lagging_Current_Power_Factor",
            "Leading_Current_Power_Factor",
            "NSM",
            "WeekStatus",
            "Day_of_week",
            "Load_Type",
        ]
        missing = [c for c in required if c not in df_raw.columns]
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan pada CSV: {missing}")

        df = df_raw.copy()
        # Enforce Anti-Data-Leakage even on uploaded CSVs
        if "CO2(tCO2)" in df.columns:
            df = df.drop(columns=["CO2(tCO2)"])

        t0 = time.perf_counter()
        df_feat = add_engineered_features(df) if self.uses_engineered else df
        preds = np.clip(self.pipeline.predict(df_feat[self.model_feature_columns]), 0.0, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        df_out = df.copy()
        df_out["Predicted_Usage_kWh"] = np.round(preds, 4)
        df_out["Estimated_Cost_IDR"] = np.round(preds * tariff_idr_per_kwh, 2)
        df_out["Estimated_CO2_kg"] = np.round(preds * co2_factor_kg_per_kwh, 4)
        df_out["Load_Severity"] = [self.classify_severity(float(v)) for v in preds]

        has_actual = "Usage_kWh" in df_out.columns
        actual_eval = None
        if has_actual:
            y_true = pd.to_numeric(df_out["Usage_kWh"], errors="coerce")
            valid = y_true.notna()
            if valid.sum() > 0:
                err = y_true[valid].to_numpy() - preds[valid.to_numpy()]
                actual_eval = {
                    "rmse_kwh": round(float(np.sqrt(np.mean(err**2))), 4),
                    "mae_kwh": round(float(np.mean(np.abs(err))), 4),
                }

        # Build time-series preview (up to 300 rows)
        preview_rows = []
        for idx, row in df_out.head(300).iterrows():
            item = {
                "index": int(idx) + 1,
                "date": str(row["date"]) if "date" in df_out.columns else f"Slot #{int(idx) + 1}",
                "nsm": int(row["NSM"]),
                "load_type": str(row["Load_Type"]),
                "predicted_kwh": float(row["Predicted_Usage_kWh"]),
                "estimated_cost_idr": float(row["Estimated_Cost_IDR"]),
                "estimated_co2_kg": float(row["Estimated_CO2_kg"]),
                "severity": str(row["Load_Severity"]),
            }
            if has_actual and pd.notna(row.get("Usage_kWh")):
                item["actual_kwh"] = round(float(row["Usage_kWh"]), 4)
            preview_rows.append(item)

        severity_counts = df_out["Load_Severity"].value_counts().to_dict()

        return {
            "model_id": self.model_id,
            "total_rows": int(len(df_out)),
            "total_predicted_kwh": round(float(np.sum(preds)), 2),
            "avg_predicted_kwh": round(float(np.mean(preds)), 2),
            "peak_predicted_kwh": round(float(np.max(preds)), 2),
            "total_estimated_cost_idr": round(float(np.sum(preds) * tariff_idr_per_kwh), 2),
            "total_estimated_co2_kg": round(float(np.sum(preds) * co2_factor_kg_per_kwh), 2),
            "inference_time_ms": round(elapsed_ms, 2),
            "severity_breakdown": {str(k): int(v) for k, v in severity_counts.items()},
            "actual_comparison": actual_eval,
            "rows": preview_rows,
            "csv_download_content": df_out.to_csv(index=False),
        }

    def simulate_what_if(
        self,
        baseline: dict[str, Any],
        scenario: dict[str, Any],
        tariff_idr_per_kwh: float,
        co2_factor_kg_per_kwh: float,
        operating_hours_per_day: float,
        operating_days_per_year: int,
    ) -> dict[str, Any]:
        b_df = self._to_dataframe(baseline)
        s_df = self._to_dataframe(scenario)
        b_kwh = float(max(0.0, self.pipeline.predict(b_df)[0]))
        s_kwh = float(max(0.0, self.pipeline.predict(s_df)[0]))

        delta_kwh = b_kwh - s_kwh  # positive = energy saved
        savings_pct = (delta_kwh / max(b_kwh, 1e-6)) * 100.0
        interval_savings_idr = delta_kwh * tariff_idr_per_kwh

        # 4 intervals of 15 minutes per operating hour
        intervals_per_year = operating_hours_per_day * 4.0 * operating_days_per_year
        annual_kwh = delta_kwh * intervals_per_year
        annual_idr = annual_kwh * tariff_idr_per_kwh
        annual_co2_kg = annual_kwh * co2_factor_kg_per_kwh

        if delta_kwh > 0.05:
            msg = (
                f"Skenario optimasi berpotensi menghemat {delta_kwh:.2f} kWh per interval 15 menit "
                f"({savings_pct:.1f}%), setara Rp {annual_idr:,.0f}/tahun dan menekan emisi {annual_co2_kg:,.1f} kg CO2/tahun."
            )
        elif delta_kwh < -0.05:
            msg = (
                f"Skenario yang diuji justru meningkatkan konsumsi sebesar {abs(delta_kwh):.2f} kWh per interval "
                f"({abs(savings_pct):.1f}% lebih tinggi dari baseline)."
            )
        else:
            msg = "Perubahan parameter menghasilkan konsumsi energi yang relatif sama dengan kondisi baseline."

        return {
            "model_id": self.model_id,
            "baseline_kwh": round(b_kwh, 4),
            "scenario_kwh": round(s_kwh, 4),
            "delta_kwh": round(delta_kwh, 4),
            "savings_pct": round(savings_pct, 2),
            "interval_savings_idr": round(interval_savings_idr, 2),
            "annualized_savings_kwh": round(annual_kwh, 2),
            "annualized_savings_idr": round(annual_idr, 2),
            "annualized_co2_saved_kg": round(annual_co2_kg, 2),
            "summary_message": msg,
        }

    def get_holdout_sample_series(self, n_points: int = 192) -> list[dict[str, Any]]:
        """Return 2-day (192 x 15-min) holdout actual vs best & runner-up predictions for UI charts."""
        if not self.holdout_preds_path.exists():
            return []
        df = pd.read_parquet(self.holdout_preds_path).head(n_points)
        best_col = self.model_id
        runner_up = self.comparison_report["comparison_results"][1]["model_id"]
        records = []
        for _, r in df.iterrows():
            records.append({
                "date": str(r["date"]),
                "load_type": str(r["Load_Type"]),
                "actual_kwh": round(float(r["actual_kwh"]), 3),
                "best_pred_kwh": round(float(r[best_col]), 3),
                "runner_up_pred_kwh": round(float(r[runner_up]), 3),
            })
        return records

    def get_sample_batch_csv(self, n_rows: int = 96) -> str:
        """Build a real 24-hour (96 x 15-min) sample CSV from the UCI dataset for 1-click batch demo."""
        from src.config import RAW_CSV_PATH  # noqa: E402

        if RAW_CSV_PATH.exists():
            df = pd.read_csv(RAW_CSV_PATH).tail(n_rows).copy()
            if "CO2(tCO2)" in df.columns:
                df = df.drop(columns=["CO2(tCO2)"])
            return df.to_csv(index=False)

        # Fallback synthetic 24-hour schedule if raw CSV is absent
        rows = []
        for step in range(n_rows):
            nsm = step * 900
            hour = nsm // 3600
            is_work = 8 <= hour <= 18
            rows.append({
                "date": f"31/12/2018 {hour:02d}:{(step % 4) * 15:02d}",
                "Lagging_Current_Reactive.Power_kVarh": 28.5 if is_work else 3.6,
                "Leading_Current_Reactive_Power_kVarh": 0.0 if is_work else 5.2,
                "Lagging_Current_Power_Factor": 85.4 if is_work else 91.0,
                "Leading_Current_Power_Factor": 100.0 if is_work else 82.0,
                "NSM": nsm,
                "WeekStatus": "Weekday",
                "Day_of_week": "Monday",
                "Load_Type": "Maximum_Load" if 10 <= hour <= 16 else ("Medium_Load" if is_work else "Light_Load"),
            })
        return pd.DataFrame(rows).to_csv(index=False)

    def get_feature_metadata(self) -> dict[str, Any]:
        return FEATURE_METADATA

    def get_figures_list(self) -> list[dict[str, Any]]:
        available = []
        for item in FIGURE_CATALOG:
            fpath = FIGURES_DIR / item["filename"]
            if fpath.exists():
                available.append({
                    **item,
                    "url": f"/api/v1/figures/{item['filename']}",
                    "size_kb": round(fpath.stat().st_size / 1024.0, 1),
                })
        return available
