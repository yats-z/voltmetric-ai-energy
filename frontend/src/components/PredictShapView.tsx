"use client";

import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Clock,
  Flame,
  Leaf,
  Loader2,
  Sparkles,
  Zap,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  api,
  formatIDR,
  formatNsmToTime,
  type DayOfWeek,
  type LoadType,
  type PresetScenario,
  type SinglePredictRequest,
  type SinglePredictResponse,
  type WeekStatus,
} from "@/lib/api";

interface Props {
  presets: PresetScenario[];
  defaultTariff: number;
  defaultCo2Factor: number;
}

const DAYS: DayOfWeek[] = [
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
  "Sunday",
];

const SEVERITY_STYLES: Record<string, string> = {
  Low: "bg-sky-50 text-sky-700 border-sky-200",
  Moderate: "bg-emerald-50 text-emerald-700 border-emerald-200",
  High: "bg-amber-50 text-amber-700 border-amber-200",
  Peak: "bg-red-50 text-red-700 border-red-200",
};

export function PredictShapView({ presets, defaultTariff, defaultCo2Factor }: Props) {
  const [form, setForm] = useState<SinglePredictRequest>({
    ...(presets[1]?.payload || {
      lagging_reactive_power_kvarh: 22.5,
      leading_reactive_power_kvarh: 0.0,
      lagging_power_factor: 88.2,
      leading_power_factor: 100.0,
      nsm: 39600,
      week_status: "Weekday",
      day_of_week: "Wednesday",
      load_type: "Medium_Load",
    }),
    tariff_idr_per_kwh: defaultTariff,
    co2_factor_kg_per_kwh: defaultCo2Factor,
  });

  const [result, setResult] = useState<SinglePredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runPrediction = async (payload: SinglePredictRequest) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.predictSingle(payload);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal melakukan prediksi");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runPrediction(form);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const applyPreset = (preset: PresetScenario) => {
    const next: SinglePredictRequest = {
      ...preset.payload,
      tariff_idr_per_kwh: form.tariff_idr_per_kwh,
      co2_factor_kg_per_kwh: form.co2_factor_kg_per_kwh,
    };
    setForm(next);
    runPrediction(next);
  };

  const handleDayChange = (day: DayOfWeek) => {
    const weekStatus: WeekStatus =
      day === "Saturday" || day === "Sunday" ? "Weekend" : "Weekday";
    setForm((prev) => ({ ...prev, day_of_week: day, week_status: weekStatus }));
  };

  const shapChartData =
    result?.shap_contributions.map((c) => ({
      label: c.feature_label,
      shap: c.shap_value_kwh,
      value: c.input_value,
    })) || [];

  return (
    <div className="space-y-6">
      {/* 1-Click Operational Presets */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {presets.map((p) => (
          <button
            key={p.id}
            type="button"
            onClick={() => applyPreset(p)}
            className="group rounded-xl border border-slate-200 bg-white p-4 text-left shadow-xs transition hover:border-blue-400 hover:bg-blue-50/30 cursor-pointer"
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-900 group-hover:text-blue-700">
                {p.name}
              </span>
              <Sparkles className="h-3.5 w-3.5 text-blue-500" />
            </div>
            <p className="mt-1 text-xs text-slate-500">{p.description}</p>
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Input Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            runPrediction(form);
          }}
          className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-5"
        >
          <div>
            <h3 className="text-base font-bold text-slate-900">
              Parameter Sensor Kelistrikan & Jadwal
            </h3>
            <p className="text-xs text-slate-500">
              Tanpa input CO2 (Anti-Data Leakage). Interval pengukuran 15 menit.
            </p>
          </div>

          {/* Reactive Power & Power Factor */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <label className="block space-y-1">
              <span className="text-xs font-semibold text-slate-700">
                Lagging Reactive Power (kVarh)
              </span>
              <input
                type="number"
                step="0.1"
                min={0}
                max={150}
                value={form.lagging_reactive_power_kvarh}
                onChange={(e) =>
                  setForm({ ...form, lagging_reactive_power_kvarh: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm focus:border-blue-500 focus:outline-none"
              />
            </label>

            <label className="block space-y-1">
              <span className="text-xs font-semibold text-slate-700">
                Leading Reactive Power (kVarh)
              </span>
              <input
                type="number"
                step="0.1"
                min={0}
                max={60}
                value={form.leading_reactive_power_kvarh}
                onChange={(e) =>
                  setForm({ ...form, leading_reactive_power_kvarh: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm focus:border-blue-500 focus:outline-none"
              />
            </label>

            <label className="block space-y-1">
              <span className="text-xs font-semibold text-slate-700">
                Lagging Power Factor (%)
              </span>
              <input
                type="number"
                step="0.1"
                min={0}
                max={100}
                value={form.lagging_power_factor}
                onChange={(e) =>
                  setForm({ ...form, lagging_power_factor: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm focus:border-blue-500 focus:outline-none"
              />
            </label>

            <label className="block space-y-1">
              <span className="text-xs font-semibold text-slate-700">
                Leading Power Factor (%)
              </span>
              <input
                type="number"
                step="0.1"
                min={0}
                max={100}
                value={form.leading_power_factor}
                onChange={(e) =>
                  setForm({ ...form, leading_power_factor: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm focus:border-blue-500 focus:outline-none"
              />
            </label>
          </div>

          {/* Time slider (NSM) */}
          <div className="space-y-1.5 rounded-lg bg-slate-50 p-3 border border-slate-200">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-700 inline-flex items-center gap-1.5">
                <Clock className="h-3.5 w-3.5 text-blue-600" />
                Jam Operasional (NSM)
              </span>
              <span className="font-mono font-bold text-blue-700">
                {formatNsmToTime(form.nsm)} ({form.nsm} s)
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={85500}
              step={900}
              value={form.nsm}
              onChange={(e) => setForm({ ...form, nsm: Number(e.target.value) })}
              className="w-full accent-blue-600 cursor-pointer"
            />
          </div>

          {/* Categorical Schedule Inputs */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <label className="block space-y-1">
              <span className="text-xs font-semibold text-slate-700">Hari Operasional</span>
              <select
                value={form.day_of_week}
                onChange={(e) => handleDayChange(e.target.value as DayOfWeek)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-blue-500 focus:outline-none"
              >
                {DAYS.map((d) => (
                  <option key={d} value={d}>
                    {d} ({d === "Saturday" || d === "Sunday" ? "Weekend" : "Weekday"})
                  </option>
                ))}
              </select>
            </label>

            <label className="block space-y-1">
              <span className="text-xs font-semibold text-slate-700">Tipe Beban (Load Type)</span>
              <select
                value={form.load_type}
                onChange={(e) => setForm({ ...form, load_type: e.target.value as LoadType })}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-blue-500 focus:outline-none"
              >
                <option value="Light_Load">Light_Load</option>
                <option value="Medium_Load">Medium_Load</option>
                <option value="Maximum_Load">Maximum_Load</option>
              </select>
            </label>
          </div>

          {/* Tariff & Emission Parameters */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 border-t border-slate-100 pt-4">
            <label className="block space-y-1">
              <span className="text-xs font-semibold text-slate-700">Tarif Listrik (Rp/kWh)</span>
              <input
                type="number"
                step="10"
                min={100}
                max={20000}
                value={form.tariff_idr_per_kwh}
                onChange={(e) =>
                  setForm({ ...form, tariff_idr_per_kwh: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm focus:border-blue-500 focus:outline-none"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-xs font-semibold text-slate-700">
                Faktor Emisi (kg CO2/kWh)
              </span>
              <input
                type="number"
                step="0.01"
                min={0.05}
                max={3.0}
                value={form.co2_factor_kg_per_kwh}
                onChange={(e) =>
                  setForm({ ...form, co2_factor_kg_per_kwh: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm focus:border-blue-500 focus:outline-none"
              />
            </label>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-blue-600 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-700 disabled:opacity-60 inline-flex items-center justify-center gap-2 cursor-pointer"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Zap className="h-4 w-4" />}
            Hitung Prediksi & Penjelasan SHAP
          </button>

          {error && (
            <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-700">
              {error}
            </div>
          )}
        </form>

        {/* Right: Prediction Outputs + Local SHAP */}
        <div className="lg:col-span-7 space-y-5">
          {result && (
            <>
              {/* Metric Cards */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-500">Prediksi Usage</span>
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[11px] font-bold ${
                        SEVERITY_STYLES[result.load_severity]
                      }`}
                    >
                      {result.load_severity}
                    </span>
                  </div>
                  <p className="mt-2 font-mono text-3xl font-extrabold text-slate-900 tabular-nums">
                    {result.predicted_usage_kwh.toFixed(2)}
                    <span className="ml-1 text-sm font-normal text-slate-500">kWh</span>
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-slate-500">
                    Inferensi + SHAP: {result.inference_time_ms.toFixed(1)} ms
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-500">Estimasi Biaya</span>
                    <Flame className="h-4 w-4 text-amber-500" />
                  </div>
                  <p className="mt-2 font-mono text-xl font-bold text-slate-900 tabular-nums">
                    {formatIDR(result.estimated_cost_idr)}
                  </p>
                  <p className="mt-1 text-xs text-slate-500">
                    Per 15 menit • Proyeksi/jam:{" "}
                    <span className="font-mono font-semibold text-slate-700">
                      {formatIDR(result.projected_hourly_cost_idr)}
                    </span>
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-500">Estimasi Emisi CO2</span>
                    <Leaf className="h-4 w-4 text-emerald-600" />
                  </div>
                  <p className="mt-2 font-mono text-2xl font-bold text-emerald-700 tabular-nums">
                    {result.estimated_co2_kg.toFixed(2)}
                    <span className="ml-1 text-xs font-normal text-slate-500">kg CO2</span>
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-slate-500">
                    Skala UCI: {result.estimated_co2_ton_uci.toFixed(5)} tCO2
                  </p>
                </div>
              </div>

              {/* Local SHAP Waterfall Bar Chart */}
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
                <div className="mb-3 flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <h4 className="text-sm font-bold text-slate-900">
                      Explainable AI — Kontribusi Fitur Lokal (SHAP)
                    </h4>
                    <p className="text-xs text-slate-500">
                      Merah mendorong konsumsi naik (+kWh), hijau menekan konsumsi turun (−kWh) dari{" "}
                      <span className="font-mono font-semibold text-slate-700">
                        Base Value = {result.shap_base_value_kwh.toFixed(2)} kWh
                      </span>
                    </p>
                  </div>
                </div>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={shapChartData}
                      layout="vertical"
                      margin={{ top: 4, right: 24, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 11, fill: "#64748b" }} unit=" kWh" />
                      <YAxis
                        type="category"
                        dataKey="label"
                        width={175}
                        tick={{ fontSize: 11, fill: "#334155" }}
                      />
                      <Tooltip
                        formatter={(val) => [`${Number(val) >= 0 ? "+" : ""}${Number(val).toFixed(3)} kWh`, "SHAP"]}
                        contentStyle={{
                          borderRadius: "8px",
                          fontSize: "12px",
                          borderColor: "#cbd5e1",
                        }}
                      />
                      <ReferenceLine x={0} stroke="#0f172a" strokeWidth={1.2} />
                      <Bar dataKey="shap" radius={[4, 4, 4, 4]}>
                        {shapChartData.map((entry, idx) => (
                          <Cell
                            key={`cell-${idx}`}
                            fill={entry.shap >= 0 ? "#dc2626" : "#059669"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Operational Recommendations */}
              <div className="rounded-xl border border-blue-200 bg-blue-50/50 p-4">
                <h4 className="text-xs font-bold uppercase tracking-wider text-blue-900 flex items-center gap-1.5">
                  <AlertTriangle className="h-4 w-4 text-blue-600" />
                  Rekomendasi Operasional Industri
                </h4>
                <ul className="mt-2 space-y-1.5 text-xs text-slate-700 leading-relaxed list-disc pl-5">
                  {result.operational_recommendations.map((rec, i) => (
                    <li key={i}>{rec}</li>
                  ))}
                </ul>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
