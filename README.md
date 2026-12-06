# VoltMetric AI — Prediksi Konsumsi Energi Industri & Estimasi Emisi CO2

Proyek penelitian ilmiah (siap dikembangkan menjadi Skripsi / Tugas Akhir) mengenai **Analisis Komparasi Algoritma Machine Learning dan Optimasi Hyperparameter untuk Prediksi Konsumsi Energi Industri Berbasis Explainable AI dan Deployment Web**.

## Ringkasan Penelitian
- **Domain Industri:** Energi Industri (Pabrik Baja — *UCI Steel Industry Energy Consumption Dataset*, 35.040 baris per 15 menit).
- **Metodologi:** CRISP-DM lengkap (Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment).
- **Kebaruan Ilmiah (*Rigor*):**
  1. **Anti-Data Leakage:** Menghapus fitur bocor `CO2(tCO2)` dari input dan menggunakan *Chronological Split* (80/20) + *TimeSeriesSplit CV*.
  2. **Komparasi Multi-Paradigma:** 6 algoritma (Ridge, Random Forest, XGBoost, LightGBM, CatBoost, MLP) × 2 skenario (Baseline vs Feature Engineering + Optimasi Optuna).
  3. **Evaluasi Multi-Kriteria:** RMSE, MAE, MAPE, $R^2$, uji signifikansi statistik **Wilcoxon Signed-Rank Test**, efisiensi komputasi (latensi & ukuran model), serta **Explainable AI (SHAP)**.
  4. **Deployment End-to-End:** Backend **FastAPI** + Web Dashboard **Next.js**.

## Dokumentasi
- **Product Requirements Document (PRD) & Alur Kerja:** [`docs/PRD.md`](docs/PRD.md)

## Rencana Struktur Repositori
```text
├── docs/          # PRD, rancangan penelitian ilmiah, dan dokumentasi skripsi
├── data/          # Panduan dataset UCI & penyimpanan data terproses
├── ml_pipeline/   # Preprocessing, eksperimen komparasi, uji statistik, SHAP, & export grafik 300 DPI
├── backend/       # FastAPI ML Inference & Research Analytics API
└── frontend/      # Next.js Industrial Energy & Carbon Estimator Dashboard
```
