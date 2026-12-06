# PRD & Alur Penelitian: Analisis Komparasi Machine Learning untuk Prediksi Konsumsi Energi Industri & Estimasi Emisi CO2

Dokumen ini menggabungkan **Rancangan Penelitian Ilmiah (siap naik menjadi Skripsi)** dengan **Product Requirements Document (PRD)** untuk tahap *deployment* aplikasi web (*FastAPI + Next.js*).

---

## 1. Langkah Awal yang Harus Dilakukan (Fase 0 — Sebelum Koding)

1. **Kunci Ruang Lingkup Tugas (Scope Lock)**
   - **Tahap 1 (Penelitian Ilmiah / Artikel Jurnal):** Fokus pada **Regresi** — memprediksi konsumsi energi listrik (`Usage_kWh`) dan menghitung estimasi biaya listrik + emisi CO2 dari hasil prediksi.
   - **Tahap 2 (Pengembangan ke Skripsi):** Dapat diperluas dengan modul **Klasifikasi Multi-Kelas** (`Load_Type`: *Light / Medium / Maximum Load*) dan **Simulasi What-If Efisiensi Energi** pada aplikasi web.
2. **Unduh Dataset Resmi UCI**
   - Sumber resmi: **UCI Machine Learning Repository — Steel Industry Energy Consumption** (ID: 851, DAEWOO Steel Co. Ltd, 35.040 baris per 15 menit selama 1 tahun, ~3 MB).
3. **Kumpulkan 5–8 Jurnal Pembanding (*Related Work*)**
   - Kata kunci: `"Steel Industry Energy Consumption" AND ("XGBoost" OR "LightGBM" OR "CatBoost" OR "Machine Learning")`.
4. **Validasi Poin Kebaruan (*Novelty*) ke Dosen Pembimbing**
   - 4 kekuatan utama: **Anti-Data Leakage**, **Komparasi 6 Model × 2 Skenario Optimasi**, **Uji Statistik Wilcoxon + Explainable AI (SHAP)**, dan **CRISP-DM tuntas sampai Deployment Web**.
5. **Eksekusi Bertahap (Milestone 1 – Milestone 5)** sesuai peta jalan di bawah.

---

## 2. Alur Penelitian & Arsitektur Sistem

### 2.1 Alur Metodologi Penelitian (CRISP-DM Lengkap)

```mermaid
flowchart TD
    A["1. Business Understanding<br/>Masalah peak load, biaya listrik, emisi CO2"] --> B["2. Data Understanding<br/>EDA 35.040 baris data UCI (15 menit)"]
    B --> C["3. Data Preparation (Anti-Leakage)<br/>Hapus fitur bocor CO2, encoding siklikal waktu,<br/>Chronological Split 80/20"]
    C --> D1["Skenario 1: Baseline<br/>6 Algoritma (Default Hyperparameter)"]
    C --> D2["Skenario 2: Optimasi<br/>6 Algoritma + Feature Engineering + Optuna Tuning"]
    D1 --> E["4. Evaluasi Komparasi Ilmiah<br/>RMSE, MAE, MAPE, R2 + Uji Wilcoxon<br/>+ Latensi Inferensi + SHAP Explainability"]
    D2 --> E
    E --> F["5. Export Artefak Ilmiah<br/>Model terbaik (.joblib), Tabel CSV/MD, Grafik 300 DPI"]
    F --> G["6. Deployment & Pengujian<br/>FastAPI ML Service + Next.js Dashboard<br/>Black-box Testing & Uji Latensi API"]
```

### 2.2 Arsitektur Sistem Deployment

```mermaid
flowchart LR
    subgraph Research["Offline ML Research Pipeline (Python)"]
        D["Dataset UCI<br/>Steel_industry_data.csv"] --> P["Preprocessing &<br/>Feature Engineering"]
        P --> T["Training & Komparasi<br/>6 Model x 2 Skenario"]
        T --> ART["Artifacts<br/>best_model.joblib<br/>metrics.json & PNG 300 DPI"]
    end

    subgraph Backend["Backend Inference API (FastAPI)"]
        ART --> LOAD["Model & SHAP<br/>Explainer Loader"]
        LOAD --> API["REST API Endpoints<br/>/predict/single<br/>/predict/batch<br/>/simulate/what-if<br/>/research/comparison"]
    end

    subgraph Frontend["Web Dashboard (Next.js + Tailwind)"]
        API <--> UI1["Dashboard Komparasi<br/>& Galeri Grafik Skripsi"]
        API <--> UI2["Prediksi Real-Time<br/>+ Kalkulator Biaya & CO2<br/>+ Grafik SHAP Lokal"]
        API <--> UI3["Batch CSV Upload<br/>& Simulasi What-If"]
    end
```

---

## 3. Product Requirements Document (PRD)

### 3.1 Informasi Proyek
| Atribut | Deskripsi |
| :--- | :--- |
| **Nama Produk / Sistem** | **VoltMetric AI** — *Industrial Energy Forecasting, Comparative Analytics & Carbon Estimator* |
| **Usulan Judul Ilmiah** | *Analisis Komparasi Algoritma Machine Learning dan Optimasi Hyperparameter untuk Prediksi Konsumsi Energi Industri Berbasis Explainable AI dan Deployment Web* |
| **Dataset Utama** | *Steel Industry Energy Consumption Dataset* (UCI Repository, 35.040 baris, interval 15 menit) |
| **Target Pengembangan** | Fase 1: Artikel Penelitian Ilmiah → Fase 2: Skripsi / Tugas Akhir Lengkap (Bab 1–5) |

### 3.2 Skema Dataset & Kebijakan Anti-Data Leakage

> **Anti-Data Leakage:** Pada dataset UCI *Steel Industry*, kolom `CO2(tCO2)` dihitung langsung dari `Usage_kWh`. Memasukkan `CO2(tCO2)` sebagai fitur input menimbulkan kebocoran data (*data leakage*). Oleh karena itu, `CO2(tCO2)` **dihapus dari fitur input** dan dihitung sebagai output estimasi dari hasil prediksi `Usage_kWh`.

| Kolom Dataset UCI | Tipe | Peran dalam Sistem |
| :--- | :--- | :--- |
| `date` | Timestamp | Indeks urutan waktu untuk *Chronological Split* (80/20) |
| `Usage_kWh` | Numerik | **Target Utama Regresi ($y$)** — Konsumsi energi (kWh) |
| `CO2(tCO2)` | Numerik | **DIHAPUS dari input (Anti-Leakage)** |
| `Lagging_Current_Reactive.Power_kVarh` | Numerik | Fitur input (daya reaktif *lagging*) |
| `Leading_Current_Reactive_Power_kVarh` | Numerik | Fitur input (daya reaktif *leading*) |
| `Lagging_Current_Power_Factor` | Numerik | Fitur input (faktor daya *lagging*, %) |
| `Leading_Current_Power_Factor` | Numerik | Fitur input (faktor daya *leading*, %) |
| `NSM` | Numerik | Fitur input (detik sejak tengah malam) + encoding siklikal sin/cos |
| `WeekStatus` | Kategorikal | Fitur input (*Weekday* / *Weekend*) |
| `Day_of_week` | Kategorikal | Fitur input (Senin–Minggu) |
| `Load_Type` | Kategorikal | Fitur input operasional (atau target klasifikasi pada ekstensi skripsi) |

### 3.3 Desain Eksperimen Komparasi Ilmiah
- **6 Algoritma:** Ridge Regression, Random Forest, XGBoost, LightGBM, CatBoost, MLP Regressor.
- **2 Skenario:** S1 Baseline (default hyperparameter) vs S2 Optimized (feature engineering siklikal/rasio + Optuna Bayesian Optimization dengan *TimeSeriesSplit 5-Fold CV*).
- **Metrik:** RMSE, MAE, MAPE, $R^2$, **Wilcoxon Signed-Rank Test**, *Training Time*, *Inference Latency*, *Model Size*, dan **SHAP**.

### 3.4 Kebutuhan Fungsional Aplikasi Web
- **FR-01 Overview & KPI Riset:** Ringkasan model terbaik, metrik evaluasi, dan badge verifikasi *Anti-Data Leakage*.
- **FR-02 Prediksi Real-Time + Estimator Biaya & CO2:** Input parameter kelistrikan & waktu → output prediksi `Usage_kWh`, estimasi biaya listrik, estimasi emisi CO2, dan grafik SHAP lokal.
- **FR-03 Batch Prediction (Upload CSV):** Upload CSV jadwal/sensor multi-periode → grafik kurva beban + export CSV.
- **FR-04 Dashboard Analisis Komparasi:** Tabel & grafik 6 model × 2 skenario, *trade-off* Akurasi vs Latensi, matriks p-value Wilcoxon, dan *Global SHAP*.
- **FR-05 Simulasi What-If Efisiensi:** Slider perubahan *Power Factor* / jam operasi untuk simulasi penghematan energi & biaya.
- **FR-06 Galeri Artefak Skripsi:** Pratinjau & unduh grafik 300 DPI (PNG) dan tabel CSV/Markdown untuk Bab 4.

### 3.5 Peta Jalan Pengembangan (Milestones)
1. **M1 — Data & EDA:** Download dataset UCI, validasi anti-leakage, pipeline preprocessing.
2. **M2 — Eksperimen Komparasi:** Training 6 model × 2 skenario, uji Wilcoxon, SHAP, export artefak 300 DPI.
3. **M3 — Backend FastAPI:** REST API inferensi, SHAP lokal, batch CSV, simulasi *what-if*, & endpoint analitik riset.
4. **M4 — Frontend Next.js:** Web Dashboard modern & interaktif terhubung ke FastAPI.
5. **M5 — Pengujian & Dokumentasi:** *Black-box testing*, *latency benchmark*, dan panduan pemetaan hasil ke Bab 4.
