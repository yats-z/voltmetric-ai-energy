"use client";

import { useState } from "react";
import { Download, FileSpreadsheet, Loader2, Upload } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, formatIDR, type BatchPredictResponse } from "@/lib/api";

interface Props {
  defaultTariff: number;
  defaultCo2Factor: number;
}

export function BatchUploadView({ defaultTariff, defaultCo2Factor }: Props) {
  const [tariff, setTariff] = useState(defaultTariff);
  const [co2Factor, setCo2Factor] = useState(defaultCo2Factor);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BatchPredictResponse | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    setLoading(true);
    setError(null);
    setFileName(file.name);
    try {
      const res = await api.predictBatch(file, tariff, co2Factor);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal memproses file CSV");
    } finally {
      setLoading(false);
    }
  };

  const runOneClickDemo = async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch(api.sampleCsvUrl());
      if (!resp.ok) throw new Error("Gagal mengunduh sampel CSV dari backend");
      const blob = await resp.blob();
      const sampleFile = new File([blob], "voltmetric_sample_24h.csv", { type: "text/csv" });
      setFileName(sampleFile.name);
      const res = await api.predictBatch(sampleFile, tariff, co2Factor);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal menjalankan demo batch CSV");
    } finally {
      setLoading(false);
    }
  };

  const downloadPredictionsCsv = () => {
    if (!result) return;
    const blob = new Blob([result.csv_download_content], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `voltmetric_predictions_${fileName || "batch.csv"}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const chartData =
    result?.rows.map((r) => ({
      label: r.date.length > 10 ? r.date.slice(11, 16) : r.date,
      Prediksi: r.predicted_kwh,
      ...(r.actual_kwh !== undefined ? { Aktual: r.actual_kwh } : {}),
    })) || [];

  return (
    <div className="space-y-6">
      {/* Upload Card */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs space-y-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <FileSpreadsheet className="h-4 w-4 text-blue-600" />
              Batch Prediction — Upload Log Sensor / Jadwal Operasi (.CSV)
            </h3>
            <p className="text-xs text-slate-500">
              Unggah file CSV berformat UCI Steel Industry (kolom <code className="font-mono">CO2(tCO2)</code> otomatis diabaikan demi kebijakan Anti-Data Leakage).
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <a
              href={api.sampleCsvUrl()}
              download="voltmetric_sample_24h.csv"
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 inline-flex items-center gap-1.5"
            >
              <Download className="h-3.5 w-3.5" />
              Unduh Sampel 24 Jam
            </a>
            <button
              type="button"
              onClick={runOneClickDemo}
              disabled={loading}
              className="rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-60 inline-flex items-center gap-1.5 cursor-pointer"
            >
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
              Coba Demo 24 Jam (96 Baris)
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <label className="text-xs space-y-1">
            <span className="font-semibold text-slate-700">Tarif Listrik (Rp/kWh)</span>
            <input
              type="number"
              value={tariff}
              onChange={(e) => setTariff(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm"
            />
          </label>
          <label className="text-xs space-y-1">
            <span className="font-semibold text-slate-700">Faktor Emisi (kg CO2/kWh)</span>
            <input
              type="number"
              step="0.01"
              value={co2Factor}
              onChange={(e) => setCo2Factor(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm"
            />
          </label>
        </div>

        <label className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50/70 p-8 text-center transition hover:border-blue-400 hover:bg-blue-50/30 cursor-pointer">
          <Upload className="h-8 w-8 text-slate-400" />
          <p className="mt-2 text-sm font-semibold text-slate-700">
            Klik untuk memilih file CSV atau tarik ke area ini
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {fileName ? `File terakhir: ${fileName}` : "Mendukung file CSV multi-jam / multi-hari"}
          </p>
          <input
            type="file"
            accept=".csv"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleFile(f);
            }}
          />
        </label>

        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-700">
            {error}
          </div>
        )}
      </div>

      {/* Results */}
      {result && (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <span className="text-xs font-semibold text-slate-500">Total Interval</span>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900">{result.total_rows}</p>
              <p className="font-mono text-[11px] text-slate-500">Batch: {result.inference_time_ms} ms</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <span className="text-xs font-semibold text-slate-500">Total Konsumsi</span>
              <p className="mt-1 font-mono text-xl font-bold text-blue-700">
                {result.total_predicted_kwh.toLocaleString("id-ID")} kWh
              </p>
              <p className="font-mono text-[11px] text-slate-500">Peak: {result.peak_predicted_kwh} kWh</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <span className="text-xs font-semibold text-slate-500">Total Estimasi Biaya</span>
              <p className="mt-1 font-mono text-lg font-bold text-slate-900">
                {formatIDR(result.total_estimated_cost_idr)}
              </p>
              <p className="font-mono text-[11px] text-slate-500">Rata-rata: {result.avg_predicted_kwh} kWh</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <span className="text-xs font-semibold text-slate-500">Total Emisi CO2</span>
              <p className="mt-1 font-mono text-xl font-bold text-emerald-700">
                {result.total_estimated_co2_kg.toFixed(1)} kg
              </p>
              <p className="font-mono text-[11px] text-slate-500">
                {(result.total_estimated_co2_kg / 1000).toFixed(3)} ton CO2
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs flex flex-col justify-between">
              <div>
                <span className="text-xs font-semibold text-slate-500">Akurasi vs Aktual</span>
                {result.actual_comparison ? (
                  <p className="mt-1 font-mono text-sm font-bold text-slate-900">
                    RMSE {result.actual_comparison.rmse_kwh} kWh
                  </p>
                ) : (
                  <p className="mt-1 text-xs text-slate-500">Tanpa label aktual</p>
                )}
              </div>
              <button
                type="button"
                onClick={downloadPredictionsCsv}
                className="mt-2 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 inline-flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" />
                Export CSV
              </button>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h4 className="text-sm font-bold text-slate-900 mb-3">
              Kurva Prediksi Beban Listrik ({result.rows.length} titik ditampilkan)
            </h4>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData} margin={{ top: 8, right: 20, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="label" tick={{ fontSize: 11 }} interval="preserveStartEnd" />
                  <YAxis tick={{ fontSize: 11 }} unit=" kWh" width={70} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Area
                    type="monotone"
                    dataKey="Prediksi"
                    stroke="#2563eb"
                    fill="#3b82f6"
                    fillOpacity={0.18}
                    strokeWidth={2}
                  />
                  {result.actual_comparison && (
                    <Area
                      type="monotone"
                      dataKey="Aktual"
                      stroke="#0f172a"
                      fill="transparent"
                      strokeDasharray="4 3"
                      strokeWidth={1.6}
                    />
                  )}
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
