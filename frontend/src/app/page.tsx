"use client";

import { useEffect, useState } from "react";
import {
  BarChart3,
  FileSpreadsheet,
  Images,
  LayoutDashboard,
  RefreshCw,
  ServerOff,
  Sliders,
  Zap,
} from "lucide-react";
import {
  api,
  API_BASE_URL,
  type ComparisonPayload,
  type FiguresPayload,
  type HealthPayload,
  type ResearchSummaryPayload,
} from "@/lib/api";
import { BatchUploadView } from "@/components/BatchUploadView";
import { ComparisonResearchView } from "@/components/ComparisonResearchView";
import { OverviewView } from "@/components/OverviewView";
import { PredictShapView } from "@/components/PredictShapView";
import { ThesisGalleryView } from "@/components/ThesisGalleryView";
import { WhatIfView } from "@/components/WhatIfView";

type TabId = "overview" | "predict" | "what-if" | "batch" | "comparison" | "artifacts";

const NAV_ITEMS: { id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "overview", label: "Overview Riset", icon: LayoutDashboard },
  { id: "predict", label: "Prediksi & SHAP", icon: Zap },
  { id: "what-if", label: "Simulasi What-If", icon: Sliders },
  { id: "batch", label: "Batch CSV", icon: FileSpreadsheet },
  { id: "comparison", label: "Komparasi 12 Model", icon: BarChart3 },
  { id: "artifacts", label: "Galeri Skripsi (300 DPI)", icon: Images },
];

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [summary, setSummary] = useState<ResearchSummaryPayload | null>(null);
  const [comparison, setComparison] = useState<ComparisonPayload | null>(null);
  const [artifacts, setArtifacts] = useState<FiguresPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, s, c, a] = await Promise.all([
        api.health(),
        api.researchSummary(),
        api.researchComparison(),
        api.researchFigures(),
      ]);
      setHealth(h);
      setSummary(s);
      setComparison(c);
      setArtifacts(a);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Tidak dapat terhubung ke Backend FastAPI."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Industrial Precision Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex h-16 items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-slate-900 text-blue-400 shadow-xs">
                <Zap className="h-5 w-5" />
              </div>
              <div>
                <h1 className="text-base font-extrabold tracking-tight text-slate-900 leading-tight">
                  VoltMetric <span className="text-blue-600">AI</span>
                </h1>
                <p className="text-[11px] font-medium text-slate-500">
                  Industrial Energy Forecasting & Comparative ML Workbench
                </p>
              </div>
            </div>

            <div className="flex items-center gap-3">
              {health ? (
                <div className="hidden sm:flex items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-800">
                  <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
                  API Active • <span className="font-mono">{health.active_model}</span>
                </div>
              ) : (
                <div className="hidden sm:flex items-center gap-2 rounded-full border border-amber-200 bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-800">
                  <span className="h-2 w-2 rounded-full bg-amber-500" />
                  Menghubungkan ke API...
                </div>
              )}
            </div>
          </div>

          {/* Navigation Tab Bar */}
          <nav className="flex gap-1 overflow-x-auto pb-2 -mb-px">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`inline-flex items-center gap-2 whitespace-nowrap rounded-lg px-3.5 py-2 text-xs font-semibold transition cursor-pointer ${
                    isActive
                      ? "bg-slate-900 text-white shadow-xs"
                      : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
        {loading && (
          <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white py-20 text-center shadow-xs">
            <RefreshCw className="h-8 w-8 animate-spin text-blue-600" />
            <p className="mt-3 text-sm font-semibold text-slate-800">
              Memuat Data Riset & Model Machine Learning...
            </p>
            <p className="mt-1 font-mono text-xs text-slate-500">{API_BASE_URL}</p>
          </div>
        )}

        {!loading && error && (
          <div className="rounded-xl border border-red-200 bg-white p-8 text-center shadow-xs max-w-xl mx-auto">
            <ServerOff className="mx-auto h-10 w-10 text-red-500" />
            <h2 className="mt-3 text-base font-bold text-slate-900">
              Backend FastAPI Belum Berjalan
            </h2>
            <p className="mt-1 text-xs text-slate-600 leading-relaxed">
              Gagal terhubung ke <code className="font-mono font-semibold">{API_BASE_URL}</code> ({error}).
              Jalankan server backend terlebih dahulu dengan perintah:
            </p>
            <pre className="mt-3 rounded-lg bg-slate-900 p-3 text-left font-mono text-xs text-emerald-300 overflow-x-auto">
              .\ml_pipeline\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
            </pre>
            <button
              type="button"
              onClick={loadAll}
              className="mt-4 inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 cursor-pointer"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Coba Hubungkan Ulang
            </button>
          </div>
        )}

        {!loading && !error && summary && comparison && artifacts && (
          <>
            {activeTab === "overview" && (
              <OverviewView
                summary={summary}
                comparison={comparison}
                onNavigate={(t) => setActiveTab(t as TabId)}
              />
            )}
            {activeTab === "predict" && (
              <PredictShapView
                presets={summary.presets}
                defaultTariff={summary.defaults.tariff_idr_per_kwh}
                defaultCo2Factor={summary.defaults.co2_factor_kg_per_kwh}
              />
            )}
            {activeTab === "what-if" && (
              <WhatIfView
                defaultTariff={summary.defaults.tariff_idr_per_kwh}
                defaultCo2Factor={summary.defaults.co2_factor_kg_per_kwh}
              />
            )}
            {activeTab === "batch" && (
              <BatchUploadView
                defaultTariff={summary.defaults.tariff_idr_per_kwh}
                defaultCo2Factor={summary.defaults.co2_factor_kg_per_kwh}
              />
            )}
            {activeTab === "comparison" && (
              <ComparisonResearchView comparison={comparison} />
            )}
            {activeTab === "artifacts" && <ThesisGalleryView artifacts={artifacts} />}
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-500">
        VoltMetric AI • UCI Steel Industry Energy Consumption (ID: 851) • CRISP-DM Comparative ML & Explainable AI Research
      </footer>
    </div>
  );
}
