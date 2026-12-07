# VoltMetric AI — Prediksi Konsumsi Energi Industri & Estimasi Emisi CO2

Proyek penelitian ilmiah **end-to-end (CRISP-DM hingga Deployment Web)** yang dirancang untuk publikasi ilmiah dan pengembangan **Skripsi / Tugas Akhir**.

> **Judul Usulan:** *Analisis Komparasi Algoritma Machine Learning dan Optimasi Hyperparameter untuk Prediksi Konsumsi Energi Industri Berbasis Explainable AI dan Deployment Web*

---

## Ringkasan Hasil Penelitian (UCI Steel Industry ID: 851)

- **Dataset:** 35.040 observasi (interval 15 menit sepanjang tahun 2018, 0 missing values, 0 duplikat).
- **Kebijakan Anti-Data Leakage:**
  - Kolom `CO2(tCO2)` memiliki korelasi Pearson **$r = 0{,}98818$** terhadap target `Usage_kWh` sehingga **dihapus dari fitur input** dan dihitung ulang sebagai estimasi emisi pasca-prediksi.
  - Menggunakan **Chronological Split 80/20** (`28.032` latih / `7.008` uji holdout) dan **TimeSeriesSplit 5-Fold CV**.
- **Komparasi 12 Konfigurasi (6 Algoritma × 2 Skenario):**
  - **Peringkat #1 Akurasi (RMSE):** `RandomForest__S1_Baseline` — **RMSE `0,6387 kWh`**, MAE `0,2434 kWh`, **$R^2 = 0{,}99959$**, ukuran `56,22 MB`, latensi tunggal `77,39 ms`.
  - **Peringkat #2 & Paling Efisien untuk Deployment:** `MLP__S2_Optimized` — **RMSE `0,6794 kWh`**, **$R^2 = 0{,}99953$**, **10× lebih cepat (`7,33 ms`)** dan **334× lebih ringan (`0,17 MB`)**.
  - **Uji Signifikansi Wilcoxon Signed-Rank ($\alpha = 0{,}05$):** **6 / 6 algoritma (100%)** mengalami penurunan MAE signifikan secara statistik ($p < 0{,}001$) setelah penambahan *domain feature engineering* + optimasi **Optuna TPE**.
- **Pengujian Sistem Deployment (Black-Box Testing):** **8 / 8 skenario PASS**, median latensi API + SHAP lokal **`52,54 ms`** (memenuhi NFR `< 100 ms`).

---

## Struktur Repositori

```text
├── docs/
│   └── PRD.md                      # Product Requirements Document & alur CRISP-DM
├── data/
│   ├── README.md                   # Dokumentasi dataset UCI & anti-leakage
│   ├── raw/                        # Steel_industry_data.csv (diunduh otomatis)
│   └── processed/                  # steel_energy_clean.parquet
├── ml_pipeline/
│   ├── pyproject.toml              # Dependensi Python (uv)
│   ├── src/
│   │   ├── config.py               # Konfigurasi kolom, threshold, & tarif PLN/CO2
│   │   ├── download_data.py        # Pengunduh otomatis UCI ID 851
│   │   ├── preprocessing.py        # Audit anti-leakage, cyclical/electrical FE, split 80/20
│   │   ├── eda.py                  # Laporan EDA & 4 grafik 300 DPI
│   │   ├── train_compare.py        # Eksperimen 12 model, Optuna, Wilcoxon, & SHAP
│   │   └── generate_charts.py      # 6 grafik komparasi, trade-off, Wilcoxon, & SHAP (300 DPI)
│   └── artifacts/
│       ├── models/                 # best_model.joblib & best_model_metadata.json
│       ├── reports/                # comparison_report.md, comparison_table.csv, eda_summary.md, api_test_report.json
│       └── figures/                # 10 grafik 300 DPI siap tempel untuk Bab 4 Skripsi
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI REST API + Swagger UI (/docs)
│   │   ├── predictor.py            # Loader model, SHAP lokal, rekomendasi, & batch CSV
│   │   └── schemas.py              # Validasi fisik input sensor (Pydantic)
│   └── tests/
│       └── test_api.py             # Automated Black-Box Testing & latency benchmark
├── frontend/                       # Next.js 15 + TypeScript + Tailwind CSS + Recharts
└── start_dev.ps1                   # Skrip praktis menjalankan Backend & Frontend bersamaan
```

---

## Panduan Menjalankan Proyek

### 1. Reproduksi Pipeline Penelitian (ML & Artefak Skripsi)
```powershell
cd ml_pipeline
uv sync --python 3.14 --no-python-downloads
.\.venv\Scripts\python.exe -m src.download_data
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.train_compare
.\.venv\Scripts\python.exe -m src.generate_charts
```

### 2. Menjalankan Uji Black-Box Backend API
```powershell
.\ml_pipeline\.venv\Scripts\python.exe backend\tests\test_api.py
```

### 3. Menjalankan Aplikasi Web (Backend FastAPI + Frontend Next.js)
**Terminal 1 — Backend FastAPI (`http://127.0.0.1:8000`, Swagger di `/docs`):**
```powershell
.\ml_pipeline\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 — Frontend Next.js (`http://localhost:3000`):**
```powershell
cd frontend
npm install
npm run dev
```

Atau jalankan keduanya sekaligus di Windows PowerShell dengan:
```powershell
.\start_dev.ps1
```

---

## Pemetaan Artefak ke Bab 4 Skripsi / Artikel Ilmiah

| Bagian Naskah | File Artefak yang Digunakan |
| :--- | :--- |
| **Bab 4.1 — EDA & Anti-Data Leakage** | `ml_pipeline/artifacts/reports/eda_summary.md` + `figures/eda_01..04_*.png` |
| **Bab 4.2 — Komparasi 12 Model & Uji Wilcoxon** | `ml_pipeline/artifacts/reports/comparison_report.md`, `comparison_table.csv` + `figures/exp_01, 02, 03, 06_*.png` |
| **Bab 4.3 — Trade-Off Deployment & SHAP (XAI)** | `figures/exp_04_accuracy_vs_latency_tradeoff.png`, `figures/exp_05_global_shap_importance.png` |
| **Bab 4.4 — Implementasi Web & Black-Box Testing** | Screenshot aplikasi `http://localhost:3000` + `ml_pipeline/artifacts/reports/api_test_report.json` |
