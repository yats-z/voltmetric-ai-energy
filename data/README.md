# Dataset — UCI Steel Industry Energy Consumption

- **Sumber Resmi:** UCI Machine Learning Repository (ID: 851)
  - URL: `https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption`
  - Direct Archive: `https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip`
- **Organisasi Sumber Data:** DAEWOO Steel Co. Ltd, Gwangyang, Korea Selatan
- **Ukuran Data:** 35.040 baris (interval 15 menit selama 365 hari pada tahun 2018), 11 kolom
- **Lisensi:** CC BY 4.0

## Cara Unduh Otomatis

```powershell
cd ml_pipeline
uv run python -m src.download_data
```

File akan disimpan ke `data/raw/Steel_industry_data.csv` (tidak ikut di-commit ke Git sesuai `.gitignore`, namun mudah direproduksi siapa saja dalam satu perintah).

## Kebijakan Anti-Data Leakage

1. **`CO2(tCO2)` DIHAPUS dari fitur input ($X$):** Pada dataset ini, `CO2(tCO2)` dihitung langsung secara deterministik dari `Usage_kWh` (~0,00046 tCO2/kWh). Memasukkannya sebagai fitur input menghasilkan *data leakage* dan metrik akurasi yang semu. Sebagai gantinya, estimasi emisi $\text{CO}_2$ dihitung dari **hasil prediksi** `Usage_kWh` pada tahap evaluasi & deployment.
2. **Chronological Split (80% Awal Latih / 20% Akhir Uji):** Tidak menggunakan *random split* agar tidak terjadi kebocoran temporal antar-interval 15 menit yang berdekatan.
