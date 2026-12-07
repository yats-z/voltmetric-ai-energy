export function getApiBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_API_BASE_URL) {
    return process.env.NEXT_PUBLIC_API_BASE_URL.replace(/\/$/, "");
  }
  if (typeof window !== "undefined" && window.location?.hostname) {
    return `http://${window.location.hostname}:8000`;
  }
  return "http://127.0.0.1:8000";
}

export const API_BASE_URL = getApiBaseUrl();

export type WeekStatus = "Weekday" | "Weekend";
export type DayOfWeek =
  | "Monday"
  | "Tuesday"
  | "Wednesday"
  | "Thursday"
  | "Friday"
  | "Saturday"
  | "Sunday";
export type LoadType = "Light_Load" | "Medium_Load" | "Maximum_Load";

export interface SensorInput {
  lagging_reactive_power_kvarh: number;
  leading_reactive_power_kvarh: number;
  lagging_power_factor: number;
  leading_power_factor: number;
  nsm: number;
  week_status: WeekStatus;
  day_of_week: DayOfWeek;
  load_type: LoadType;
}

export interface SinglePredictRequest extends SensorInput {
  tariff_idr_per_kwh: number;
  co2_factor_kg_per_kwh: number;
}

export interface ShapContribution {
  feature: string;
  feature_label: string;
  input_value: number;
  shap_value_kwh: number;
  direction: "increase" | "decrease" | "neutral";
}

export interface SinglePredictResponse {
  model_id: string;
  predicted_usage_kwh: number;
  load_severity: "Low" | "Moderate" | "High" | "Peak";
  estimated_cost_idr: number;
  projected_hourly_cost_idr: number;
  estimated_co2_kg: number;
  estimated_co2_ton_uci: number;
  inference_time_ms: number;
  shap_base_value_kwh: number;
  shap_contributions: ShapContribution[];
  operational_recommendations: string[];
}

export interface WhatIfRequest {
  baseline: SensorInput;
  scenario: SensorInput;
  tariff_idr_per_kwh: number;
  co2_factor_kg_per_kwh: number;
  operating_hours_per_day: number;
  operating_days_per_year: number;
}

export interface WhatIfResponse {
  model_id: string;
  baseline_kwh: number;
  scenario_kwh: number;
  delta_kwh: number;
  savings_pct: number;
  interval_savings_idr: number;
  annualized_savings_kwh: number;
  annualized_savings_idr: number;
  annualized_co2_saved_kg: number;
  summary_message: string;
}

export interface BatchRowResult {
  index: number;
  date: string;
  nsm: number;
  load_type: string;
  predicted_kwh: number;
  actual_kwh?: number;
  estimated_cost_idr: number;
  estimated_co2_kg: number;
  severity: string;
}

export interface BatchPredictResponse {
  model_id: string;
  total_rows: number;
  total_predicted_kwh: number;
  avg_predicted_kwh: number;
  peak_predicted_kwh: number;
  total_estimated_cost_idr: number;
  total_estimated_co2_kg: number;
  inference_time_ms: number;
  severity_breakdown: Record<string, number>;
  actual_comparison: { rmse_kwh: number; mae_kwh: number } | null;
  rows: BatchRowResult[];
  csv_download_content: string;
}

export interface ModelComparisonRow {
  model_id: string;
  algorithm: string;
  scenario: "S1_Baseline" | "S2_Optimized";
  feature_count_raw: number;
  cv_rmse_mean: number;
  cv_rmse_std: number;
  cv_r2_mean: number;
  rmse: number;
  mae: number;
  mape_pct: number;
  smape_pct: number;
  r2: number;
  train_time_sec: number;
  tune_time_sec: number;
  inference_latency_single_ms: number;
  inference_latency_batch_ms: number;
  model_size_mb: number;
}

export interface WilcoxonScenarioRow {
  algorithm: string;
  baseline_mae: number;
  optimized_mae: number;
  mae_improvement_kwh: number;
  s2_better: boolean;
  statistic: number;
  p_value: number;
  significant_at_0_05: boolean;
}

export interface WilcoxonBestRow {
  best_model: string;
  compared_model: string;
  statistic: number;
  p_value: number;
  p_value_holm: number;
  significant_holm_0_05: boolean;
  best_model_win_rate_pct: number;
  mean_abs_error_reduction_kwh: number;
}

export interface GlobalShapRow {
  feature: string;
  mean_abs_shap: number;
  mean_signed_shap: number;
}

export interface HoldoutSamplePoint {
  date: string;
  load_type: string;
  actual_kwh: number;
  best_pred_kwh: number;
  runner_up_pred_kwh: number;
}

export interface ComparisonPayload {
  protocol: {
    dataset: string;
    split: string;
    cv_strategy: string;
    random_seed: number;
    anti_leakage: {
      dropped_columns: string[];
      pearson_r_co2_vs_usage: number;
      empirical_co2_per_kwh_median_ton: number;
      justification: string;
    };
  };
  best_model: ModelComparisonRow;
  comparison_results: ModelComparisonRow[];
  wilcoxon_tests: {
    test_name: string;
    alpha: number;
    best_vs_others: WilcoxonBestRow[];
    scenario_s1_vs_s2_by_algorithm: WilcoxonScenarioRow[];
  };
  shap_summary: {
    explainer_type: string;
    samples_explained: number;
    base_value_kwh: number;
    global_feature_importance: GlobalShapRow[];
  };
  holdout_sample_series: HoldoutSamplePoint[];
}

export interface PresetScenario {
  id: string;
  name: string;
  description: string;
  payload: SensorInput;
}

export interface ResearchSummaryPayload {
  eda_summary: {
    dataset_name: string;
    total_rows: number;
    date_range: { start: string; end: string };
    data_quality: { total_missing_values: number; duplicate_rows: number };
    chronological_split: {
      train_rows: number;
      train_start: string;
      train_end: string;
      test_rows: number;
      test_start: string;
      test_end: string;
    };
  };
  best_model: ModelComparisonRow;
  leakage_audit: {
    dropped_columns: string[];
    pearson_r_co2_vs_usage: number;
    empirical_co2_per_kwh_median_ton: number;
    justification: string;
  };
  presets: PresetScenario[];
  defaults: {
    tariff_idr_per_kwh: number;
    co2_factor_kg_per_kwh: number;
  };
}

export interface FigureItem {
  filename: string;
  title: string;
  chapter: string;
  category: string;
  url: string;
  size_kb: number;
}

export interface FiguresPayload {
  figures: FigureItem[];
  reports: { filename: string; url: string; mime: string }[];
}

export interface HealthPayload {
  status: string;
  service: string;
  active_model: string;
  holdout_rmse_kwh: number;
  holdout_r2: number;
  anti_leakage_verified: boolean;
  dropped_leakage_columns: string[];
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiBaseUrl()}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail ? JSON.stringify(err.detail) : detail;
    } catch {
      // ignore non-JSON error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetchJson<HealthPayload>("/health"),
  researchSummary: () => fetchJson<ResearchSummaryPayload>("/api/v1/research/summary"),
  researchComparison: () => fetchJson<ComparisonPayload>("/api/v1/research/comparison"),
  researchFigures: () => fetchJson<FiguresPayload>("/api/v1/research/figures"),
  predictSingle: (payload: SinglePredictRequest) =>
    fetchJson<SinglePredictResponse>("/api/v1/predict/single", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  simulateWhatIf: (payload: WhatIfRequest) =>
    fetchJson<WhatIfResponse>("/api/v1/simulate/what-if", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  predictBatch: async (
    file: File,
    tariffIdrPerKwh: number,
    co2FactorKgPerKwh: number
  ): Promise<BatchPredictResponse> => {
    const form = new FormData();
    form.append("file", file);
    const qs = new URLSearchParams({
      tariff_idr_per_kwh: String(tariffIdrPerKwh),
      co2_factor_kg_per_kwh: String(co2FactorKgPerKwh),
    });
    return fetchJson<BatchPredictResponse>(`/api/v1/predict/batch?${qs.toString()}`, {
      method: "POST",
      body: form,
    });
  },
  sampleCsvUrl: () => `${getApiBaseUrl()}/api/v1/predict/sample-csv`,
  assetUrl: (relativePath: string) => `${getApiBaseUrl()}${relativePath}`,
};

export function formatIDR(value: number): string {
  return new Intl.NumberFormat("id-ID", {
    style: "currency",
    currency: "IDR",
    maximumFractionDigits: 0,
  }).format(value);
}

export function formatNsmToTime(nsm: number): string {
  const clamped = Math.max(0, Math.min(86400, Math.round(nsm)));
  const hours = Math.floor(clamped / 3600) % 24;
  const mins = Math.floor((clamped % 3600) / 60);
  return `${String(hours).padStart(2, "0")}:${String(mins).padStart(2, "0")}`;
}
