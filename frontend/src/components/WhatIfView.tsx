"use client";

import { useEffect, useState } from "react";
import { ArrowRight, Leaf, Loader2, Sliders, TrendingDown } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  api,
  formatIDR,
  formatNsmToTime,
  type LoadType,
  type SensorInput,
  type WhatIfResponse,
} from "@/lib/api";

interface Props {
  defaultTariff: number;
  defaultCo2Factor: number;
}

export function WhatIfView({ defaultTariff, defaultCo2Factor }: Props) {
  const [baseline, setBaseline] = useState<SensorInput>({
    lagging_reactive_power_kvarh: 45.0,
    leading_reactive_power_kvarh: 0.0,
    lagging_power_factor: 76.0,
    leading_power_factor: 100.0,
    nsm: 43200,
    week_status: "Weekday",
    day_of_week: "Wednesday",
    load_type: "Maximum_Load",
  });

  const [scenario, setScenario] = useState<SensorInput>({
    lagging_reactive_power_kvarh: 18.0,
    leading_reactive_power_kvarh: 0.0,
    lagging_power_factor: 92.0,
    leading_power_factor: 100.0,
    nsm: 43200,
    week_status: "Weekday",
    day_of_week: "Wednesday",
    load_type: "Medium_Load",
  });

  const [hoursPerDay, setHoursPerDay] = useState(8);
  const [daysPerYear, setDaysPerYear] = useState(260);
  const [result, setResult] = useState<WhatIfResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const runSimulation = async () => {
    setLoading(true);
    try {
      const res = await api.simulateWhatIf({
        baseline,
        scenario,
        tariff_idr_per_kwh: defaultTariff,
        co2_factor_kg_per_kwh: defaultCo2Factor,
        operating_hours_per_day: hoursPerDay,
        operating_days_per_year: daysPerYear,
      });
      setResult(res);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runSimulation();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const compareData = result
    ? [
        { name: "Kondisi Baseline", kwh: result.baseline_kwh, color: "#64748b" },
        {
          name: "Skenario Optimasi",
          kwh: result.scenario_kwh,
          color: result.delta_kwh >= 0 ? "#059669" : "#dc2626",
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <Sliders className="h-4 w-4 text-blue-600" />
              Simulasi &ldquo;What-If&rdquo; Efisiensi Energi & Koreksi Faktor Daya
            </h3>
            <p className="text-xs text-slate-500">
              Bandingkan kondisi operasi eksisting vs skenario optimasi (misal: pemasangan capacitor bank untuk menaikkan Power Factor atau penjadwalan ulang beban).
            </p>
          </div>
          <button
            type="button"
            onClick={runSimulation}
            disabled={loading}
            className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 inline-flex items-center gap-1.5 cursor-pointer"
          >
            {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ArrowRight className="h-3.5 w-3.5" />}
            Jalankan Simulasi
          </button>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-2">
          {/* Baseline Card */}
          <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-4">
            <span className="inline-block rounded-md bg-slate-200 px-2.5 py-0.5 text-xs font-bold text-slate-700">
              A. Kondisi Baseline (Saat Ini)
            </span>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="font-medium text-slate-700">Lagging Reactive Power</span>
                <span className="font-mono font-bold">{baseline.lagging_reactive_power_kvarh} kVarh</span>
              </div>
              <input
                type="range"
                min={0}
                max={95}
                step={0.5}
                value={baseline.lagging_reactive_power_kvarh}
                onChange={(e) =>
                  setBaseline({ ...baseline, lagging_reactive_power_kvarh: Number(e.target.value) })
                }
                className="w-full accent-slate-600 cursor-pointer"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="font-medium text-slate-700">Lagging Power Factor</span>
                <span className="font-mono font-bold">{baseline.lagging_power_factor}%</span>
              </div>
              <input
                type="range"
                min={50}
                max={100}
                step={0.5}
                value={baseline.lagging_power_factor}
                onChange={(e) =>
                  setBaseline({ ...baseline, lagging_power_factor: Number(e.target.value) })
                }
                className="w-full accent-slate-600 cursor-pointer"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <label className="text-xs space-y-1">
                <span className="font-medium text-slate-700">Load Type</span>
                <select
                  value={baseline.load_type}
                  onChange={(e) => setBaseline({ ...baseline, load_type: e.target.value as LoadType })}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="Light_Load">Light_Load</option>
                  <option value="Medium_Load">Medium_Load</option>
                  <option value="Maximum_Load">Maximum_Load</option>
                </select>
              </label>
              <label className="text-xs space-y-1">
                <span className="font-medium text-slate-700">Jam ({formatNsmToTime(baseline.nsm)})</span>
                <input
                  type="range"
                  min={0}
                  max={85500}
                  step={1800}
                  value={baseline.nsm}
                  onChange={(e) => setBaseline({ ...baseline, nsm: Number(e.target.value) })}
                  className="w-full accent-slate-600 mt-2 cursor-pointer"
                />
              </label>
            </div>
          </div>

          {/* Target Optimization Scenario Card */}
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-4 space-y-4">
            <span className="inline-block rounded-md bg-emerald-100 px-2.5 py-0.5 text-xs font-bold text-emerald-800">
              B. Skenario Optimasi (Usulan)
            </span>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="font-medium text-slate-700">Lagging Reactive Power</span>
                <span className="font-mono font-bold text-emerald-700">
                  {scenario.lagging_reactive_power_kvarh} kVarh
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={95}
                step={0.5}
                value={scenario.lagging_reactive_power_kvarh}
                onChange={(e) =>
                  setScenario({ ...scenario, lagging_reactive_power_kvarh: Number(e.target.value) })
                }
                className="w-full accent-emerald-600 cursor-pointer"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="font-medium text-slate-700">Lagging Power Factor (Koreksi Cap. Bank)</span>
                <span className="font-mono font-bold text-emerald-700">
                  {scenario.lagging_power_factor}%
                </span>
              </div>
              <input
                type="range"
                min={50}
                max={100}
                step={0.5}
                value={scenario.lagging_power_factor}
                onChange={(e) =>
                  setScenario({ ...scenario, lagging_power_factor: Number(e.target.value) })
                }
                className="w-full accent-emerald-600 cursor-pointer"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <label className="text-xs space-y-1">
                <span className="font-medium text-slate-700">Load Type</span>
                <select
                  value={scenario.load_type}
                  onChange={(e) => setScenario({ ...scenario, load_type: e.target.value as LoadType })}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="Light_Load">Light_Load</option>
                  <option value="Medium_Load">Medium_Load</option>
                  <option value="Maximum_Load">Maximum_Load</option>
                </select>
              </label>
              <label className="text-xs space-y-1">
                <span className="font-medium text-slate-700">Jam ({formatNsmToTime(scenario.nsm)})</span>
                <input
                  type="range"
                  min={0}
                  max={85500}
                  step={1800}
                  value={scenario.nsm}
                  onChange={(e) => setScenario({ ...scenario, nsm: Number(e.target.value) })}
                  className="w-full accent-emerald-600 mt-2 cursor-pointer"
                />
              </label>
            </div>
          </div>
        </div>

        {/* Annualization settings */}
        <div className="mt-4 flex flex-wrap items-center gap-4 border-t border-slate-100 pt-4 text-xs">
          <label className="inline-flex items-center gap-2">
            <span className="text-slate-600 font-medium">Jam Operasi / Hari:</span>
            <input
              type="number"
              min={1}
              max={24}
              value={hoursPerDay}
              onChange={(e) => setHoursPerDay(Number(e.target.value))}
              className="w-16 rounded border border-slate-300 px-2 py-1 font-mono"
            />
          </label>
          <label className="inline-flex items-center gap-2">
            <span className="text-slate-600 font-medium">Hari Kerja / Tahun:</span>
            <input
              type="number"
              min={1}
              max={365}
              value={daysPerYear}
              onChange={(e) => setDaysPerYear(Number(e.target.value))}
              className="w-20 rounded border border-slate-300 px-2 py-1 font-mono"
            />
          </label>
        </div>
      </div>

      {/* Results */}
      {result && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h4 className="text-sm font-bold text-slate-900 mb-3">
              Perbandingan Konsumsi Energi (kWh / 15 menit)
            </h4>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={compareData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 11 }} unit=" kWh" />
                  <Tooltip formatter={(val) => [`${Number(val).toFixed(2)} kWh`, "Prediksi"]} />
                  <Bar dataKey="kwh" radius={[6, 6, 0, 0]} barSize={56}>
                    {compareData.map((d, idx) => (
                      <Cell key={idx} fill={d.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="lg:col-span-7 space-y-4">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                <span className="text-xs font-semibold text-slate-500">Efisiensi Energi</span>
                <p
                  className={`mt-1 font-mono text-2xl font-extrabold tabular-nums ${
                    result.savings_pct >= 0 ? "text-emerald-600" : "text-red-600"
                  }`}
                >
                  {result.savings_pct >= 0 ? "-" : "+"}
                  {Math.abs(result.savings_pct).toFixed(1)}%
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500">
                  {result.baseline_kwh.toFixed(2)} → {result.scenario_kwh.toFixed(2)} kWh
                </p>
              </div>

              <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 shadow-xs">
                <span className="text-xs font-semibold text-emerald-800 inline-flex items-center gap-1">
                  <TrendingDown className="h-3.5 w-3.5" />
                  Penghematan / Tahun
                </span>
                <p className="mt-1 font-mono text-lg font-extrabold text-emerald-700 tabular-nums">
                  {formatIDR(result.annualized_savings_idr)}
                </p>
                <p className="mt-1 font-mono text-xs text-emerald-800/80">
                  {result.annualized_savings_kwh.toLocaleString("id-ID")} kWh/tahun
                </p>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                <span className="text-xs font-semibold text-slate-500 inline-flex items-center gap-1">
                  <Leaf className="h-3.5 w-3.5 text-emerald-600" />
                  Reduksi Emisi CO2
                </span>
                <p className="mt-1 font-mono text-xl font-extrabold text-slate-900 tabular-nums">
                  {(result.annualized_co2_saved_kg / 1000).toFixed(2)}
                  <span className="ml-1 text-xs font-normal text-slate-500">ton/thn</span>
                </p>
                <p className="mt-1 font-mono text-xs text-slate-500">
                  {result.annualized_co2_saved_kg.toLocaleString("id-ID")} kg CO2
                </p>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm text-slate-700 leading-relaxed shadow-xs">
              <strong className="text-slate-900">Ringkasan Dampak Bisnis: </strong>
              {result.summary_message}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
