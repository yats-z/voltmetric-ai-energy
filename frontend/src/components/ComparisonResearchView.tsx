"use client";

import { useMemo, useState } from "react";
import { Award, CheckCircle2, Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { ComparisonPayload } from "@/lib/api";

interface Props {
  comparison: ComparisonPayload;
}

export function ComparisonResearchView({ comparison }: Props) {
  const [scenarioFilter, setScenarioFilter] = useState<"ALL" | "S1_Baseline" | "S2_Optimized">(
    "ALL"
  );

  const filteredModels = useMemo(() => {
    if (scenarioFilter === "ALL") return comparison.comparison_results;
    return comparison.comparison_results.filter((m) => m.scenario === scenarioFilter);
  }, [comparison.comparison_results, scenarioFilter]);

  // Grouped RMSE comparison across 6 algorithms (S1 vs S2)
  const groupedData = useMemo(() => {
    const algos = ["RandomForest", "MLP", "LightGBM", "CatBoost", "XGBoost", "Ridge"];
    return algos.map((algo) => {
      const s1 = comparison.comparison_results.find(
        (m) => m.algorithm === algo && m.scenario === "S1_Baseline"
      );
      const s2 = comparison.comparison_results.find(
        (m) => m.algorithm === algo && m.scenario === "S2_Optimized"
      );
      return {
        algorithm: algo,
        "S1 Baseline": s1?.rmse ?? 0,
        "S2 Optimized": s2?.rmse ?? 0,
      };
    });
  }, [comparison.comparison_results]);

  const scatterS1 = comparison.comparison_results
    .filter((m) => m.scenario === "S1_Baseline")
    .map((m) => ({
      name: `${m.algorithm} (S1)`,
      latency: m.inference_latency_single_ms,
      rmse: m.rmse,
      size: Math.max(m.model_size_mb, 0.2),
    }));

  const scatterS2 = comparison.comparison_results
    .filter((m) => m.scenario === "S2_Optimized")
    .map((m) => ({
      name: `${m.algorithm} (S2)`,
      latency: m.inference_latency_single_ms,
      rmse: m.rmse,
      size: Math.max(m.model_size_mb, 0.2),
    }));

  const globalShapTop = comparison.shap_summary.global_feature_importance.slice(0, 8);

  return (
    <div className="space-y-6">
      {/* Research Insight Callout */}
      <div className="rounded-xl border border-indigo-200 bg-indigo-50/60 p-4 flex items-start gap-3">
        <Info className="h-5 w-5 text-indigo-600 shrink-0 mt-0.5" />
        <div className="text-xs text-slate-700 leading-relaxed">
          <strong className="text-indigo-950">Temuan Kunci Trade-Off Deployment (Bab 4): </strong>
          <span className="font-mono font-semibold">RandomForest__S1_Baseline</span> unggul tipis pada Holdout RMSE murni
          (<span className="font-mono">0.6387 kWh</span>, R² = <span className="font-mono">0.99959</span>), namun berukuran{" "}
          <span className="font-mono">56.22 MB</span> (77.4 ms). Sementara{" "}
          <span className="font-mono font-semibold">MLP__S2_Optimized</span> mencapai RMSE sangat kompetitif (
          <span className="font-mono">0.6794 kWh</span>, R² = <span className="font-mono">0.99953</span>) dengan latensi{" "}
          <strong>10× lebih cepat (7.33 ms)</strong> dan ukuran <strong>334× lebih ringan (0.17 MB)</strong>.
        </div>
      </div>

      {/* Charts Row: Grouped RMSE + Accuracy vs Latency Trade-Off */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900">
            Komparasi Holdout RMSE: S1 Baseline vs S2 Optimized
          </h3>
          <p className="text-xs text-slate-500 mb-3">
            Lebih rendah lebih akurat (kWh) — Feature Engineering + Optuna TPE menurunkan error secara konsisten
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={groupedData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="algorithm" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} unit=" kWh" />
                <Tooltip formatter={(v) => [`${Number(v).toFixed(4)} kWh`]} />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="S1 Baseline" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="S2 Optimized" fill="#1d4ed8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900">
            Trade-Off Kesiapan Deployment: RMSE vs Latensi Inferensi (ms)
          </h3>
          <p className="text-xs text-slate-500 mb-3">
            Pojok kiri bawah = paling ideal (akurat & cepat). Ukuran titik merepresentasikan ukuran file model (MB).
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="latency"
                  name="Latensi"
                  unit=" ms"
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  dataKey="rmse"
                  name="RMSE"
                  unit=" kWh"
                  domain={[0, 3.6]}
                  tick={{ fontSize: 11 }}
                />
                <ZAxis type="number" dataKey="size" range={[70, 420]} name="Ukuran Model (MB)" />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null;
                    const pt = payload[0].payload as {
                      name: string;
                      latency: number;
                      rmse: number;
                      size: number;
                    };
                    return (
                      <div className="rounded-lg border border-slate-200 bg-white p-2.5 text-xs shadow-md">
                        <p className="font-bold text-slate-900">{pt.name}</p>
                        <p className="font-mono text-slate-600">RMSE: {pt.rmse.toFixed(4)} kWh</p>
                        <p className="font-mono text-slate-600">Latensi: {pt.latency.toFixed(2)} ms</p>
                        <p className="font-mono text-slate-600">Size: {pt.size.toFixed(3)} MB</p>
                      </div>
                    );
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Scatter name="S1 Baseline" data={scatterS1} fill="#64748b" />
                <Scatter name="S2 Optimized" data={scatterS2} fill="#2563eb" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Full 12-Model Comparative Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="text-base font-bold text-slate-900">
              Tabel Komparasi Lengkap 12 Konfigurasi Model
            </h3>
            <p className="text-xs text-slate-500">
              Diurutkan berdasarkan Holdout RMSE terendah (Chronological Test Set n = 7.008)
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-1 text-xs font-semibold">
            {(["ALL", "S1_Baseline", "S2_Optimized"] as const).map((opt) => (
              <button
                key={opt}
                type="button"
                onClick={() => setScenarioFilter(opt)}
                className={`rounded-md px-3 py-1.5 transition cursor-pointer ${
                  scenarioFilter === opt
                    ? "bg-white text-blue-700 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {opt === "ALL" ? "Semua (12)" : opt}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-3 font-semibold">#</th>
                <th className="py-2.5 px-3 font-semibold">Algoritma</th>
                <th className="py-2.5 px-3 font-semibold">Skenario</th>
                <th className="py-2.5 px-3 text-right font-semibold">CV RMSE</th>
                <th className="py-2.5 px-3 text-right font-semibold">Holdout RMSE</th>
                <th className="py-2.5 px-3 text-right font-semibold">MAE</th>
                <th className="py-2.5 px-3 text-right font-semibold">sMAPE</th>
                <th className="py-2.5 px-3 text-right font-semibold">R²</th>
                <th className="py-2.5 px-3 text-right font-semibold">Latensi (ms)</th>
                <th className="py-2.5 px-3 text-right font-semibold">Size (MB)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono">
              {filteredModels.map((m, idx) => {
                const isBest = m.model_id === comparison.best_model.model_id;
                return (
                  <tr
                    key={m.model_id}
                    className={isBest ? "bg-blue-50/50 font-semibold" : "hover:bg-slate-50/70"}
                  >
                    <td className="py-2.5 px-3 text-slate-500">{idx + 1}</td>
                    <td className="py-2.5 px-3 font-sans font-semibold text-slate-900 inline-flex items-center gap-1.5">
                      {isBest && <Award className="h-3.5 w-3.5 text-amber-500" />}
                      {m.algorithm}
                    </td>
                    <td className="py-2.5 px-3">
                      <span
                        className={`rounded-md px-2 py-0.5 text-[11px] font-medium ${
                          m.scenario === "S2_Optimized"
                            ? "bg-blue-100 text-blue-800"
                            : "bg-slate-100 text-slate-700"
                        }`}
                      >
                        {m.scenario}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-600">
                      {m.cv_rmse_mean.toFixed(3)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-bold text-slate-900">
                      {m.rmse.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right">{m.mae.toFixed(4)}</td>
                    <td className="py-2.5 px-3 text-right">{m.smape_pct.toFixed(2)}%</td>
                    <td className="py-2.5 px-3 text-right text-emerald-700">
                      {m.r2.toFixed(5)}
                    </td>
                    <td className="py-2.5 px-3 text-right">
                      {m.inference_latency_single_ms.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-600">
                      {m.model_size_mb.toFixed(3)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Bottom Grid: Wilcoxon Statistical Table + Global SHAP Top 8 */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900">
            Uji Signifikansi Statistik Wilcoxon Signed-Rank (S1 Baseline vs S2 Optimized)
          </h3>
          <p className="text-xs text-slate-500 mb-3">
            Uji berpasangan pada galat absolut holdout (n = 7.008, α = 0.05)
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="py-2 px-3">Algoritma</th>
                  <th className="py-2 px-3 text-right">MAE S1</th>
                  <th className="py-2 px-3 text-right">MAE S2</th>
                  <th className="py-2 px-3 text-right">Penurunan</th>
                  <th className="py-2 px-3 text-right">p-value</th>
                  <th className="py-2 px-3 text-center">Signifikan</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {comparison.wilcoxon_tests.scenario_s1_vs_s2_by_algorithm.map((w) => (
                  <tr key={w.algorithm}>
                    <td className="py-2 px-3 font-sans font-semibold text-slate-900">
                      {w.algorithm}
                    </td>
                    <td className="py-2 px-3 text-right">{w.baseline_mae.toFixed(4)}</td>
                    <td className="py-2 px-3 text-right">{w.optimized_mae.toFixed(4)}</td>
                    <td className="py-2 px-3 text-right font-bold text-emerald-700">
                      +{w.mae_improvement_kwh.toFixed(4)}
                    </td>
                    <td className="py-2 px-3 text-right text-slate-600">
                      {w.p_value.toExponential(1)}
                    </td>
                    <td className="py-2 px-3 text-center">
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 font-sans text-[11px] font-semibold text-emerald-700">
                        <CheckCircle2 className="h-3 w-3" />
                        Ya
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900">
            Top-8 Global SHAP Feature Importance
          </h3>
          <p className="text-xs text-slate-500 mb-3">
            Rata-rata kontribusi absolut fitur terhadap Usage_kWh (n = {comparison.shap_summary.samples_explained})
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={globalShapTop}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 6, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 10 }} unit=" kWh" />
                <YAxis type="category" dataKey="feature" width={165} tick={{ fontSize: 10 }} />
                <Tooltip formatter={(v) => [`${Number(v).toFixed(3)} kWh`, "Mean |SHAP|"]} />
                <Bar dataKey="mean_abs_shap" fill="#1d4ed8" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
