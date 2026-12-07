"use client";

import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  Gauge,
  ShieldCheck,
  TrendingDown,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ComparisonPayload, ResearchSummaryPayload } from "@/lib/api";

interface Props {
  summary: ResearchSummaryPayload;
  comparison: ComparisonPayload;
  onNavigate: (tab: string) => void;
}

export function OverviewView({ summary, comparison, onNavigate }: Props) {
  const best = comparison.best_model;
  const runnerUp = comparison.comparison_results[1];
  const wilcoxonAllSig = comparison.wilcoxon_tests.scenario_s1_vs_s2_by_algorithm.filter(
    (r) => r.significant_at_0_05 && r.s2_better
  ).length;

  const chartData = comparison.holdout_sample_series.map((pt, idx) => ({
    slot: idx + 1,
    label: pt.date.slice(5, 16),
    Aktual: pt.actual_kwh,
    [best.algorithm + " (Rank #1)"]: pt.best_pred_kwh,
    [runnerUp.algorithm + " (Rank #2)"]: pt.runner_up_pred_kwh,
  }));

  const crispSteps = [
    { step: "1", title: "Business Understanding", desc: "Peak load, biaya listrik & emisi CO2" },
    { step: "2", title: "Data Understanding", desc: "35.040 baris UCI (0 missing)" },
    { step: "3", title: "Anti-Leakage Prep", desc: "Hapus CO2 + Split 80/20" },
    { step: "4", title: "Modeling (12 Model)", desc: "6 Algoritma × 2 Skenario" },
    { step: "5", title: "Evaluasi & XAI", desc: "Wilcoxon Test + SHAP" },
    { step: "6", title: "Web Deployment", desc: "FastAPI + Next.js (< 100 ms)" },
  ];

  return (
    <div className="space-y-6">
      {/* Anti-Data Leakage & Research Rigor Banner */}
      <div className="rounded-xl border border-slate-200 bg-gradient-to-r from-slate-900 via-slate-900 to-blue-950 p-6 text-white shadow-sm">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="space-y-2 max-w-3xl">
            <div className="inline-flex items-center gap-2 rounded-full bg-emerald-500/15 border border-emerald-400/30 px-3 py-1 text-xs font-semibold text-emerald-300">
              <ShieldCheck className="h-3.5 w-3.5" />
              Anti-Data Leakage Verified • Chronological 80/20 Split • UCI ID 851
            </div>
            <h2 className="text-xl font-bold tracking-tight sm:text-2xl">
              Analisis Komparasi Machine Learning untuk Prediksi Konsumsi Energi Industri
            </h2>
            <p className="text-sm text-slate-300 leading-relaxed">
              Kolom bocor <code className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-xs text-amber-300">CO2(tCO2)</code>{" "}
              (korelasi Pearson <span className="font-mono font-semibold text-white">r = {summary.leakage_audit.pearson_r_co2_vs_usage}</span> terhadap target)
              dihapus secara otomatis dari input model dan dihitung ulang sebagai estimasi emisi pasca-prediksi.
            </p>
          </div>
          <div className="flex flex-wrap gap-2.5 shrink-0">
            <button
              onClick={() => onNavigate("predict")}
              className="rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-500 cursor-pointer"
            >
              Uji Prediksi Real-Time
            </button>
            <button
              onClick={() => onNavigate("comparison")}
              className="rounded-lg border border-white/20 bg-white/10 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-white/20 cursor-pointer"
            >
              Lihat Komparasi 12 Model
            </button>
          </div>
        </div>
      </div>

      {/* 4 Primary Research KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Model RMSE Terbaik
            </span>
            <Cpu className="h-4 w-4 text-blue-600" />
          </div>
          <p className="mt-2 font-mono text-lg font-bold text-slate-900">
            {best.algorithm}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Skenario: <span className="font-mono font-medium text-slate-700">{best.scenario}</span>
          </p>
          <div className="mt-3 flex items-center gap-2 text-xs font-medium text-emerald-700 bg-emerald-50 rounded-md px-2.5 py-1 w-fit">
            <CheckCircle2 className="h-3.5 w-3.5" />
            R² = {best.r2.toFixed(5)}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Holdout Error (7.008 Data)
            </span>
            <TrendingDown className="h-4 w-4 text-emerald-600" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-slate-900 tabular-nums">
            {best.rmse.toFixed(4)} <span className="text-sm font-normal text-slate-500">kWh</span>
          </p>
          <p className="mt-1 text-xs text-slate-500 font-mono">
            MAE: {best.mae.toFixed(4)} kWh • sMAPE: {best.smape_pct.toFixed(2)}%
          </p>
          <p className="mt-2 text-xs text-slate-500">
            Runner-up: <span className="font-semibold text-slate-700">{runnerUp.algorithm} ({runnerUp.rmse.toFixed(4)} kWh)</span>
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Uji Statistik Wilcoxon
            </span>
            <Activity className="h-4 w-4 text-indigo-600" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-slate-900 tabular-nums">
            {wilcoxonAllSig} / 6 <span className="text-sm font-normal text-slate-500">Algoritma</span>
          </p>
          <p className="mt-1 text-xs text-slate-600">
            Signifikan membaik (<span className="font-mono">p &lt; 0.001</span>) dari S1 ke S2 Optimized
          </p>
          <p className="mt-2 text-xs text-indigo-700 font-medium">
            Ridge −61.4% RMSE • MLP −39.1% RMSE
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Efisiensi & Skala Data
            </span>
            <Gauge className="h-4 w-4 text-amber-600" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-slate-900 tabular-nums">
            {summary.eda_summary.total_rows.toLocaleString("id-ID")}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Train 28.032 • Holdout 7.008 (interval 15 mnt)
          </p>
          <p className="mt-2 text-xs text-slate-600 font-mono">
            API + SHAP: ~52.5 ms (NFR &lt; 100 ms)
          </p>
        </div>
      </div>

      {/* Holdout Actual vs Predicted Interactive Chart */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="text-base font-bold text-slate-900">
              Kurva Beban Holdout Test (48 Jam Pertama — 192 Interval 15 Menit)
            </h3>
            <p className="text-xs text-slate-500">
              Perbandingan konsumsi aktual vs prediksi model peringkat #1 ({best.model_id}) dan #2 ({runnerUp.model_id})
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-md bg-slate-100 px-2.5 py-1 font-mono text-xs text-slate-600">
            <Database className="h-3.5 w-3.5" />
            Holdout: Okt–Des 2018
          </span>
        </div>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 8, right: 20, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="label"
                tick={{ fontSize: 11, fill: "#64748b" }}
                interval={23}
              />
              <YAxis
                tick={{ fontSize: 11, fill: "#64748b" }}
                unit=" kWh"
                width={72}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#ffffff",
                  borderColor: "#cbd5e1",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <Line
                type="monotone"
                dataKey="Aktual"
                stroke="#0f172a"
                strokeWidth={2.2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey={`${best.algorithm} (Rank #1)`}
                stroke="#2563eb"
                strokeWidth={1.8}
                strokeDasharray="5 3"
                dot={false}
              />
              <Line
                type="monotone"
                dataKey={`${runnerUp.algorithm} (Rank #2)`}
                stroke="#059669"
                strokeWidth={1.6}
                strokeDasharray="2 2"
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* CRISP-DM Lifecycle Strip */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="text-sm font-bold text-slate-900 mb-3">
          Status Metodologi CRISP-DM End-to-End (Penelitian Ilmiah → Skripsi)
        </h3>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-6">
          {crispSteps.map((s) => (
            <div
              key={s.step}
              className="rounded-lg border border-slate-200 bg-slate-50/70 p-3"
            >
              <div className="flex items-center justify-between">
                <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-blue-600 font-mono text-[11px] font-bold text-white">
                  {s.step}
                </span>
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              </div>
              <p className="mt-2 text-xs font-bold text-slate-900">{s.title}</p>
              <p className="mt-0.5 text-[11px] text-slate-500">{s.desc}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
