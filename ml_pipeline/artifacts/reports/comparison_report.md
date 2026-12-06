# Hasil Eksperimen Komparasi Model Machine Learning (Milestone 2)

- **Model Terbaik (Holdout RMSE Terendah):** `RandomForest__S1_Baseline`
- **Performa Holdout:** RMSE = `0.6387 kWh`, MAE = `0.2434 kWh`, $R^2$ = `0.999586`, sMAPE = `2.42%`
- **Efisiensi Deployment:** Latensi Tunggal = `77.387 ms`, Ukuran Model = `56.221 MB`

## 1. Tabel Komparasi 12 Konfigurasi (6 Algoritma × 2 Skenario)
| Rank | Algoritma | Skenario | CV RMSE (5-Fold) | Holdout RMSE | Holdout MAE | sMAPE (%) | $R^2$ | Train (s) | Latensi (ms) | Size (MB) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **RandomForest** | `S1_Baseline` | 1.2673 ± 0.5178 | **0.6387** | 0.2434 | 2.42% | 0.99959 | 3.02 | 77.387 | 56.221 |
| 2 | **MLP** | `S2_Optimized` | 1.0878 ± 0.3513 | **0.6794** | 0.4263 | 5.48% | 0.99953 | 3.94 | 7.333 | 0.168 |
| 3 | **RandomForest** | `S2_Optimized` | 1.3611 ± 0.7243 | **0.7580** | 0.2381 | 2.00% | 0.99942 | 5.66 | 74.855 | 41.990 |
| 4 | **LightGBM** | `S2_Optimized` | 1.1483 ± 0.4040 | **0.8592** | 0.3907 | 4.80% | 0.99925 | 1.24 | 15.152 | 0.715 |
| 5 | **CatBoost** | `S2_Optimized` | 1.3385 ± 0.3592 | **0.9154** | 0.5041 | 5.03% | 0.99915 | 4.24 | 7.801 | 0.210 |
| 6 | **XGBoost** | `S2_Optimized` | 1.1665 ± 0.3779 | **0.9215** | 0.3768 | 4.41% | 0.99914 | 6.29 | 12.326 | 1.420 |
| 7 | **XGBoost** | `S1_Baseline` | 1.4341 ± 0.3711 | **0.9864** | 0.5006 | 4.50% | 0.99901 | 2.63 | 12.086 | 0.254 |
| 8 | **LightGBM** | `S1_Baseline` | 1.4000 ± 0.3604 | **1.0676** | 0.5503 | 9.76% | 0.99884 | 0.45 | 16.076 | 0.186 |
| 9 | **CatBoost** | `S1_Baseline` | 1.3685 ± 0.3709 | **1.0977** | 0.6205 | 10.66% | 0.99878 | 1.73 | 7.489 | 0.084 |
| 10 | **MLP** | `S1_Baseline` | 1.6748 ± 0.8397 | **1.1150** | 0.6097 | 6.32% | 0.99874 | 7.61 | 6.973 | 0.078 |
| 11 | **Ridge** | `S2_Optimized` | 5.0611 ± 0.7806 | **3.2841** | 2.3335 | 22.34% | 0.98904 | 0.07 | 7.088 | 0.002 |
| 12 | **Ridge** | `S1_Baseline` | 9.1196 ± 0.5631 | **8.5033** | 6.6145 | 76.73% | 0.92653 | 0.07 | 6.771 | 0.002 |

## 2. Uji Signifikansi Statistik — Dampak Feature Engineering & Optuna (S1 vs S2)
| Algoritma | MAE Baseline (S1) | MAE Optimized (S2) | Penurunan MAE (kWh) | p-value (Wilcoxon) | Signifikan ($p < 0.05$) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Ridge | 6.6145 | 2.3335 | +4.2811 | 0.000e+00 | Ya |
| RandomForest | 0.2434 | 0.2381 | +0.0053 | 4.163e-12 | Ya |
| XGBoost | 0.5006 | 0.3768 | +0.1238 | 2.955e-124 | Ya |
| LightGBM | 0.5503 | 0.3907 | +0.1596 | 2.906e-149 | Ya |
| CatBoost | 0.6205 | 0.5041 | +0.1164 | 1.455e-59 | Ya |
| MLP | 0.6097 | 0.4263 | +0.1834 | 3.635e-47 | Ya |

## 3. Uji Signifikansi Statistik — Model Terbaik (`RandomForest__S1_Baseline`) vs Model Lainnya
| Model Pembanding | Win Rate Model Terbaik (%) | Penurunan MAE (kWh) | p-value (Holm) | Signifikan |
| :--- | ---: | ---: | ---: | :---: |
| `Ridge__S1_Baseline` | 98.40% | +6.3711 | 0.000e+00 | Ya |
| `Ridge__S2_Optimized` | 96.50% | +2.0901 | 0.000e+00 | Ya |
| `XGBoost__S1_Baseline` | 77.61% | +0.2572 | 0.000e+00 | Ya |
| `LightGBM__S1_Baseline` | 79.39% | +0.3069 | 0.000e+00 | Ya |
| `CatBoost__S1_Baseline` | 82.89% | +0.3771 | 0.000e+00 | Ya |
| `CatBoost__S2_Optimized` | 78.51% | +0.2607 | 0.000e+00 | Ya |
| `MLP__S1_Baseline` | 84.12% | +0.3663 | 0.000e+00 | Ya |
| `MLP__S2_Optimized` | 80.92% | +0.1829 | 0.000e+00 | Ya |
| `LightGBM__S2_Optimized` | 71.43% | +0.1473 | 8.206e-254 | Ya |
| `XGBoost__S2_Optimized` | 70.12% | +0.1334 | 5.572e-216 | Ya |
| `RandomForest__S2_Optimized` | 44.81% | -0.0053 | 4.163e-12 | Ya |

## 4. Top-10 Fitur Paling Berpengaruh (Global SHAP — Model Terbaik)
| Rank | Fitur | Mean \|SHAP\| (kWh) | Mean Signed SHAP (kWh) |
| ---: | :--- | ---: | ---: |
| 1 | `Lagging_Current_Reactive.Power_kVarh` | 27.1766 | -2.6363 |
| 2 | `Lagging_Current_Power_Factor` | 8.4857 | -0.5952 |
| 3 | `Leading_Current_Power_Factor` | 2.9097 | +0.6883 |
| 4 | `Load_Type_Light_Load` | 2.3912 | +0.6003 |
| 5 | `Leading_Current_Reactive_Power_kVarh` | 0.3842 | -0.0968 |
| 6 | `NSM` | 0.0944 | +0.0816 |
| 7 | `Load_Type_Medium_Load` | 0.0129 | +0.0101 |
| 8 | `Day_of_week_Sunday` | 0.0112 | +0.0005 |
| 9 | `Load_Type_Maximum_Load` | 0.0073 | +0.0041 |
| 10 | `Day_of_week_Monday` | 0.0056 | +0.0010 |
