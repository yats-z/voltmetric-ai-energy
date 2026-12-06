"""Milestone 2 — Export 6 Publication-Grade (300 DPI) Comparative & XAI Figures for Thesis Bab 4."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DATE_COL, FIGURES_DIR, MODELS_DIR, REPORTS_DIR

sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)


def generate_all_experiment_charts() -> list[str]:
    """Read comparison_results.json, holdout_predictions.parquet, and SHAP payload to render 6 figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    report = json.loads((REPORTS_DIR / "comparison_results.json").read_text(encoding="utf-8"))
    preds_df = pd.read_parquet(REPORTS_DIR / "holdout_predictions.parquet")
    shap_npz = np.load(MODELS_DIR / "best_model_shap_payload.npz", allow_pickle=True)

    results_df = pd.DataFrame(report["comparison_results"])
    best_model = report["best_model"]
    wilcoxon_res = report["wilcoxon_tests"]

    created = []

    p1 = FIGURES_DIR / "exp_01_model_comparison_rmse_r2.png"
    _plot_model_comparison(results_df, p1)
    created.append(p1.name)

    p2 = FIGURES_DIR / "exp_02_actual_vs_predicted_best.png"
    _plot_actual_vs_predicted(preds_df, best_model, p2)
    created.append(p2.name)

    p3 = FIGURES_DIR / "exp_03_residual_analysis.png"
    _plot_residual_analysis(preds_df, best_model, p3)
    created.append(p3.name)

    p4 = FIGURES_DIR / "exp_04_accuracy_vs_latency_tradeoff.png"
    _plot_accuracy_vs_latency(results_df, p4)
    created.append(p4.name)

    p5 = FIGURES_DIR / "exp_05_global_shap_importance.png"
    _plot_global_shap(shap_npz, best_model, p5)
    created.append(p5.name)

    p6 = FIGURES_DIR / "exp_06_wilcoxon_scenario_impact.png"
    _plot_wilcoxon_impact(wilcoxon_res, p6)
    created.append(p6.name)

    print(f"[OK] Generated {len(created)} comparative & XAI figures (300 DPI) in {FIGURES_DIR}")
    return created


def _plot_model_comparison(df: pd.DataFrame, out_path) -> None:
    algo_order = (
        df[df["scenario"] == "S2_Optimized"]
        .sort_values("rmse")["algorithm"]
        .tolist()
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    sns.barplot(
        data=df,
        x="algorithm",
        y="rmse",
        hue="scenario",
        order=algo_order,
        palette={"S1_Baseline": "#94a3b8", "S2_Optimized": "#1d4ed8"},
        ax=axes[0],
    )
    axes[0].set_title("Perbandingan Holdout RMSE: Baseline (S1) vs Optimized (S2)", fontweight="bold")
    axes[0].set_xlabel("Algoritma")
    axes[0].set_ylabel("RMSE (kWh) — Lebih Rendah Lebih Baik")
    axes[0].tick_params(axis="x", rotation=18)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    sns.barplot(
        data=df,
        x="algorithm",
        y="r2",
        hue="scenario",
        order=algo_order,
        palette={"S1_Baseline": "#cbd5e1", "S2_Optimized": "#059669"},
        ax=axes[1],
    )
    axes[1].set_title("Perbandingan Holdout R²: Baseline (S1) vs Optimized (S2)", fontweight="bold")
    axes[1].set_xlabel("Algoritma")
    axes[1].set_ylabel("R² Score — Lebih Tinggi Lebih Baik")
    axes[1].set_ylim(max(0.0, float(df["r2"].min()) - 0.08), 1.02)
    axes[1].tick_params(axis="x", rotation=18)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_actual_vs_predicted(preds_df: pd.DataFrame, best_model: dict, out_path) -> None:
    mid = best_model["model_id"]
    y_true = preds_df["actual_kwh"].to_numpy()
    y_pred = preds_df[mid].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left: Actual vs Predicted scatter
    axes[0].scatter(y_true, y_pred, alpha=0.25, s=10, color="#1d4ed8", edgecolors="none")
    lim_max = max(float(y_true.max()), float(y_pred.max())) * 1.03
    axes[0].plot([0, lim_max], [0, lim_max], color="#dc2626", linestyle="--", linewidth=1.6, label="Ideal (y = ŷ)")
    axes[0].set_title(
        f"Actual vs Predicted — {mid}\n(RMSE = {best_model['rmse']:.3f} kWh, R² = {best_model['r2']:.5f})",
        fontweight="bold",
    )
    axes[0].set_xlabel("Aktual Usage (kWh)")
    axes[0].set_ylabel("Prediksi Usage (kWh)")
    axes[0].legend()

    # Right: 5-day time-series window (480 x 15-min steps) from holdout set
    window = preds_df.iloc[:480]
    axes[1].plot(window[DATE_COL], window["actual_kwh"], label="Aktual", color="#0f172a", linewidth=1.3)
    axes[1].plot(window[DATE_COL], window[mid], label=f"Prediksi ({best_model['algorithm']})", color="#2563eb", linestyle="--", linewidth=1.2, alpha=0.9)
    axes[1].set_title("Cuplikan Kurva Beban 5 Hari Pertama Holdout Test", fontweight="bold")
    axes[1].set_xlabel("Tanggal (Holdout Period)")
    axes[1].set_ylabel("Usage (kWh)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_residual_analysis(preds_df: pd.DataFrame, best_model: dict, out_path) -> None:
    mid = best_model["model_id"]
    residuals = preds_df["actual_kwh"] - preds_df[mid]
    tmp = pd.DataFrame({"Residual (kWh)": residuals, "Load_Type": preds_df["Load_Type"]})

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    sns.histplot(residuals, bins=60, kde=True, color="#4f46e5", ax=axes[0])
    axes[0].axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Distribusi Residual ({mid})", fontweight="bold")
    axes[0].set_xlabel("Residual = Aktual − Prediksi (kWh)")
    axes[0].set_ylabel("Frekuensi")

    order = ["Light_Load", "Medium_Load", "Maximum_Load"]
    sns.boxplot(
        data=tmp,
        x="Load_Type",
        y="Residual (kWh)",
        hue="Load_Type",
        order=order,
        palette=["#38bdf8", "#f59e0b", "#ef4444"],
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.3)
    axes[1].set_title("Sebaran Residual Berdasarkan Load Type (Tanpa Outlier Ekstrem)", fontweight="bold")
    axes[1].set_xlabel("Load Type")
    axes[1].set_ylabel("Residual (kWh)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_accuracy_vs_latency(df: pd.DataFrame, out_path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    colors = {"S1_Baseline": "#64748b", "S2_Optimized": "#1d4ed8"}
    markers = {"S1_Baseline": "o", "S2_Optimized": "D"}

    for scenario, grp in df.groupby("scenario"):
        sizes = np.clip(grp["model_size_mb"] * 45.0, 55.0, 480.0)
        ax.scatter(
            grp["inference_latency_single_ms"],
            grp["rmse"],
            s=sizes,
            alpha=0.82,
            c=colors[scenario],
            marker=markers[scenario],
            edgecolors="#0f172a",
            linewidths=0.7,
            label=scenario,
        )
        for _, row in grp.iterrows():
            tag = f"{row['algorithm']} ({'S2' if scenario == 'S2_Optimized' else 'S1'})"
            ax.annotate(
                tag,
                (row["inference_latency_single_ms"], row["rmse"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8.2,
            )

    ax.set_xscale("log")
    ax.set_title("Trade-Off Kesiapan Deployment: Holdout RMSE vs Latensi Inferensi Tunggal\n(Ukuran Titik = Ukuran File Model MB)", fontweight="bold")
    ax.set_xlabel("Latensi Inferensi Tunggal (ms, skala log) — Lebih Kiri Lebih Cepat")
    ax.set_ylabel("Holdout RMSE (kWh) — Lebih Bawah Lebih Akurat")
    ax.legend(title="Skenario")
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_global_shap(shap_npz, best_model: dict, out_path) -> None:
    shap_vals = shap_npz["shap_values"]
    X_trans = shap_npz["X_transformed"]
    feature_names = [str(f) for f in shap_npz["feature_names"]]

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:12]
    top_names = [feature_names[i] for i in top_idx][::-1]
    top_mean_abs = mean_abs[top_idx][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    # Left: Mean |SHAP| bar plot
    axes[0].barh(top_names, top_mean_abs, color="#1d4ed8", alpha=0.9)
    axes[0].set_title(f"Top-12 Global Feature Importance (Mean |SHAP|)\nModel: {best_model['model_id']}", fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP value| (dampak rata-rata terhadap kWh)")
    for idx, val in enumerate(top_mean_abs):
        axes[0].text(val + max(top_mean_abs) * 0.015, idx, f"{val:.2f}", va="center", fontsize=8.5)

    # Right: Beeswarm-style colored scatter of SHAP values
    rng = np.random.default_rng(42)
    for y_pos, feat_i in enumerate(top_idx[::-1]):
        sv = shap_vals[:, feat_i]
        fv = X_trans[:, feat_i]
        # Normalize feature value for color mapping
        f_min, f_max = np.percentile(fv, 2), np.percentile(fv, 98)
        f_norm = np.clip((fv - f_min) / max(f_max - f_min, 1e-9), 0.0, 1.0)
        jitter = rng.uniform(-0.22, 0.22, size=len(sv))
        sc = axes[1].scatter(
            sv,
            np.full_like(sv, y_pos, dtype=float) + jitter,
            c=f_norm,
            cmap="coolwarm",
            s=8,
            alpha=0.55,
            edgecolors="none",
        )
    axes[1].axvline(0.0, color="#334155", linestyle="--", linewidth=1.1)
    axes[1].set_yticks(range(len(top_names)))
    axes[1].set_yticklabels(top_names)
    axes[1].set_title("Distribusi Dampak Fitur (SHAP Summary Plot)", fontweight="bold")
    axes[1].set_xlabel("SHAP value (kontribusi terhadap prediksi Usage_kWh)")
    cbar = fig.colorbar(sc, ax=axes[1], fraction=0.04, pad=0.02)
    cbar.set_label("Nilai Fitur (Rendah → Tinggi)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_wilcoxon_impact(wilcoxon_res: dict, out_path) -> None:
    df = pd.DataFrame(wilcoxon_res["scenario_s1_vs_s2_by_algorithm"])
    df = df.sort_values("mae_improvement_kwh", ascending=True)

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    bar_colors = ["#059669" if v > 0 else "#dc2626" for v in df["mae_improvement_kwh"]]
    bars = ax.barh(df["algorithm"], df["mae_improvement_kwh"], color=bar_colors, alpha=0.88)
    ax.axvline(0.0, color="#0f172a", linewidth=1.0)

    for bar, (_, row) in zip(bars, df.iterrows()):
        p = row["p_value"]
        sig_star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        val = row["mae_improvement_kwh"]
        offset = 0.02 if val >= 0 else -0.02
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f} kWh ({sig_star}, p={p:.1e})",
            va="center",
            ha=ha,
            fontsize=8.8,
        )

    ax.set_title("Uji Signifikansi Wilcoxon: Penurunan MAE dari S1_Baseline ke S2_Optimized\n(Nilai Positif = S2 Lebih Baik; *** p < 0.001)", fontweight="bold")
    ax.set_xlabel("Penurunan MAE = MAE(S1) − MAE(S2) (kWh)")
    ax.margins(x=0.28)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    generate_all_experiment_charts()
