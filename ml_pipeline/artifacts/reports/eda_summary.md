# Laporan EDA & Verifikasi Anti-Data Leakage (Milestone 1)

- **Dataset:** UCI Steel Industry Energy Consumption (ID: 851)
- **Jumlah Baris:** 35,040 observasi (interval 15 menit)
- **Rentang Waktu:** `2018-01-01 00:00:00` s.d. `2018-12-31 23:45:00`
- **Missing Values:** 0 | **Duplikat Baris:** 0

## 1. Audit Anti-Data Leakage
- **Kolom Dihapus:** `CO2(tCO2)`
- **Korelasi Pearson `CO2(tCO2)` vs `Usage_kWh`:** `0.98818`
- **Faktor Emisi Empiris Dataset:** `0.000461` tCO2/kWh (median pada baris CO2 > 0; rasio total `0.000421` tCO2/kWh)
- **Kesimpulan:** CO2(tCO2) exhibits near-perfect linear correlation (r = 0.9882) with Usage_kWh because emissions are deterministically derived from energy consumption (~0.00046 tCO2/kWh, rounded to 2 decimals). Retaining it as an input predictor constitutes target leakage.

## 2. Pembagian Data (Chronological Split 80/20)
- **Data Latih (80%):** 28,032 baris (`2018-01-01 00:00:00` s.d. `2018-10-19 23:45:00`)
- **Data Uji Holdout (20%):** 7,008 baris (`2018-10-20 00:00:00` s.d. `2018-12-31 23:45:00`)

## 3. Statistik Deskriptif Variabel Numerik
| Variabel | Mean | Std | Min | Median | Max | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Usage_kWh` | 27.3869 | 33.4444 | 0.0000 | 4.5700 | 157.1800 | 1.1974 |
| `Lagging_Current_Reactive.Power_kVarh` | 13.0354 | 16.3060 | 0.0000 | 5.0000 | 96.9100 | 1.4379 |
| `Leading_Current_Reactive_Power_kVarh` | 3.8709 | 7.4245 | 0.0000 | 0.0000 | 27.7600 | 1.7343 |
| `Lagging_Current_Power_Factor` | 80.5781 | 18.9213 | 0.0000 | 87.9600 | 100.0000 | -0.6061 |
| `Leading_Current_Power_Factor` | 84.3679 | 30.4565 | 0.0000 | 100.0000 | 100.0000 | -1.5120 |
| `NSM` | 42750.0000 | 24940.5343 | 0.0000 | 42750.0000 | 85500.0000 | 0.0000 |
| `CO2(tCO2)` | 0.0115 | 0.0162 | 0.0000 | 0.0000 | 0.0700 | 1.1494 |

## 4. Ringkasan Berdasarkan Load Type
| Load Type | Jumlah | Persentase | Mean kWh | Median kWh | Max kWh |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Light_Load` | 18,072 | 51.58% | 8.63 | 3.31 | 140.29 |
| `Maximum_Load` | 7,272 | 20.75% | 59.27 | 56.63 | 151.67 |
| `Medium_Load` | 9,696 | 27.67% | 38.45 | 34.44 | 157.18 |
