"""Milestone 1 — Exploratory Data Analysis (EDA) & Anti-Leakage Verification Report.

Generates:
- ml_pipeline/artifacts/reports/eda_summary.json
- ml_pipeline/artifacts/reports/eda_summary.md
- ml_pipeline/artifacts/figures/eda_01..04_*.png (300 DPI thesis-ready figures)
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DATE_COL,
    FIGURES_DIR,
    NUMERIC_BASE_COLS,
    RAW_CSV_PATH,
    REPORTS_DIR,
    TARGET_COL,
    TRAIN_RATIO,
)
from src.preprocessing import (
    chronological_train_test_split,
    load_raw_dataset,
    prepare_clean_dataset,
)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def run_eda() -> dict:
    """Execute full EDA, anti-leakage verification, and export 300-DPI figures."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_dataset(RAW_CSV_PATH)
    df_clean, leakage_audit = prepare_clean_dataset(RAW_CSV_PATH)
    train_df, test_df = chronological_train_test_split(df_clean, TRAIN_RATIO)

    # 1. Data quality & descriptive statistics
    missing_counts = {k: int(v) for k, v in df_raw.isna().sum().items()}
    duplicate_rows = int(df_raw.duplicated().sum())
    duplicate_timestamps = int(df_raw[DATE_COL].duplicated().sum())

    numeric_cols_for_stats = [TARGET_COL] + NUMERIC_BASE_COLS + ["CO2(tCO2)"]
    desc_stats = {}
    for col in numeric_cols_for_stats:
        s = df_raw[col]
        desc_stats[col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "q25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "q75": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
            "skewness": round(float(s.skew()), 4),
        }

    load_type_summary = {}
    for lt, grp in df_raw.groupby("Load_Type"):
        load_type_summary[str(lt)] = {
            "count": int(len(grp)),
            "percentage": round(float(len(grp) / len(df_raw) * 100.0), 2),
            "mean_kwh": round(float(grp[TARGET_COL].mean()), 4),
            "median_kwh": round(float(grp[TARGET_COL].median()), 4),
            "max_kwh": round(float(grp[TARGET_COL].max()), 4),
        }

    week_status_summary = {}
    for ws, grp in df_raw.groupby("WeekStatus"):
        week_status_summary[str(ws)] = {
            "count": int(len(grp)),
            "percentage": round(float(len(grp) / len(df_raw) * 100.0), 2),
            "mean_kwh": round(float(grp[TARGET_COL].mean()), 4),
        }

    summary = {
        "dataset_name": "UCI Steel Industry Energy Consumption (ID: 851)",
        "total_rows": int(len(df_raw)),
        "total_raw_columns": int(df_raw.shape[1]),
        "date_range": {
            "start": str(df_raw[DATE_COL].min()),
            "end": str(df_raw[DATE_COL].max()),
        },
        "data_quality": {
            "total_missing_values": int(sum(missing_counts.values())),
            "missing_by_column": missing_counts,
            "duplicate_rows": duplicate_rows,
            "duplicate_timestamps": duplicate_timestamps,
        },
        "chronological_split": {
            "train_ratio": TRAIN_RATIO,
            "train_rows": int(len(train_df)),
            "train_start": str(train_df[DATE_COL].min()),
            "train_end": str(train_df[DATE_COL].max()),
            "test_rows": int(len(test_df)),
            "test_start": str(test_df[DATE_COL].min()),
            "test_end": str(test_df[DATE_COL].max()),
        },
        "leakage_audit": leakage_audit,
        "descriptive_statistics": desc_stats,
        "load_type_summary": load_type_summary,
        "week_status_summary": week_status_summary,
    }

    # Save JSON report
    json_path = REPORTS_DIR / "eda_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 2. Generate 300-DPI Thesis-Ready EDA Figures
    _plot_target_and_load_type(df_raw, FIGURES_DIR / "eda_01_target_distribution_and_load_type.png")
    _plot_leakage_audit(df_raw, leakage_audit, FIGURES_DIR / "eda_02_leakage_audit_co2_vs_usage.png")
    _plot_temporal_profiles(df_raw, train_df, test_df, FIGURES_DIR / "eda_03_temporal_load_profile.png")
    _plot_correlation_heatmap(df_raw, FIGURES_DIR / "eda_04_correlation_heatmap.png")

    # 3. Export Markdown Summary (ready for Thesis Chapter 4.1)
    _write_markdown_report(summary, REPORTS_DIR / "eda_summary.md")
    print(f"[OK] EDA summary saved to {json_path} and {REPORTS_DIR / 'eda_summary.md'}")
    print(f"[OK] 4 EDA figures (300 DPI) saved in {FIGURES_DIR}")
    return summary


def _plot_target_and_load_type(df: pd.DataFrame, out_path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.histplot(df[TARGET_COL], bins=50, kde=True, color="#1d4ed8", ax=axes[0])
    axes[0].axvline(df[TARGET_COL].mean(), color="#dc2626", linestyle="--", linewidth=1.5, label=f"Mean = {df[TARGET_COL].mean():.2f} kWh")
    axes[0].axvline(df[TARGET_COL].median(), color="#16a34a", linestyle=":", linewidth=1.5, label=f"Median = {df[TARGET_COL].median():.2f} kWh")
    axes[0].set_title("Distribusi Konsumsi Energi (Usage_kWh)", fontweight="bold")
    axes[0].set_xlabel("Usage (kWh)")
    axes[0].set_ylabel("Frekuensi")
    axes[0].legend()

    order = ["Light_Load", "Medium_Load", "Maximum_Load"]
    sns.boxplot(
        data=df,
        x="Load_Type",
        y=TARGET_COL,
        hue="Load_Type",
        order=order,
        palette=["#38bdf8", "#f59e0b", "#ef4444"],
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Sebaran Usage_kWh Berdasarkan Load Type", fontweight="bold")
    axes[1].set_xlabel("Tipe Beban (Load_Type)")
    axes[1].set_ylabel("Usage (kWh)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_leakage_audit(df: pd.DataFrame, audit: dict, out_path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    sample = df.sample(n=min(6000, len(df)), random_state=42)
    ax.scatter(
        sample["CO2(tCO2)"],
        sample[TARGET_COL],
        alpha=0.35,
        s=14,
        color="#dc2626",
        edgecolors="none",
    )
    r_val = audit.get("pearson_r_co2_vs_usage", 0.0)
    ax.set_title(
        f"Audit Data Leakage: CO2(tCO2) vs Usage_kWh (Pearson r = {r_val:.4f})",
        fontweight="bold",
    )
    ax.set_xlabel("CO2(tCO2) [DIHAPUS DARI INPUT MODEL]")
    ax.set_ylabel("Usage_kWh (Variabel Target)")
    ax.annotate(
        "Korelasi linear hampir sempurna:\nCO2 dihitung langsung dari Usage_kWh.\nWajib dihapus agar bebas data leakage.",
        xy=(sample["CO2(tCO2)"].quantile(0.75), sample[TARGET_COL].quantile(0.75)),
        xytext=(0.01, 115),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fef2f2", edgecolor="#dc2626"),
        arrowprops=dict(arrowstyle="->", color="#dc2626"),
        fontsize=9.5,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_temporal_profiles(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Hourly profile Weekday vs Weekend
    tmp = df.copy()
    tmp["Hour"] = tmp["NSM"] // 3600
    hourly = tmp.groupby(["Hour", "WeekStatus"], as_index=False)[TARGET_COL].mean()
    sns.lineplot(
        data=hourly,
        x="Hour",
        y=TARGET_COL,
        hue="WeekStatus",
        marker="o",
        palette={"Weekday": "#1d4ed8", "Weekend": "#059669"},
        ax=axes[0],
    )
    axes[0].set_title("Profil Rata-Rata Beban 24 Jam (Weekday vs Weekend)", fontweight="bold")
    axes[0].set_xlabel("Jam Operasional (0–23)")
    axes[0].set_ylabel("Rata-Rata Usage (kWh)")
    axes[0].set_xticks(range(0, 24, 2))

    # Right: Daily mean usage with chronological 80/20 split boundary
    daily = df.set_index(DATE_COL)[TARGET_COL].resample("D").mean().reset_index()
    split_date = test_df[DATE_COL].min()
    axes[1].plot(daily[DATE_COL], daily[TARGET_COL], color="#334155", linewidth=1.2, label="Daily Mean Usage")
    axes[1].axvline(split_date, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Split 80/20 ({split_date.strftime('%Y-%m-%d')})")
    axes[1].axvspan(daily[DATE_COL].min(), split_date, color="#dbeafe", alpha=0.35, label="Train (80%)")
    axes[1].axvspan(split_date, daily[DATE_COL].max(), color="#fee2e2", alpha=0.35, label="Test Holdout (20%)")
    axes[1].set_title("Tren Harian & Batas Chronological Split (80/20)", fontweight="bold")
    axes[1].set_xlabel("Tanggal (2018)")
    axes[1].set_ylabel("Rata-Rata Harian (kWh)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_correlation_heatmap(df: pd.DataFrame, out_path) -> None:
    cols = [TARGET_COL] + NUMERIC_BASE_COLS
    corr = df[cols].corr()
    short_names = [
        "Usage_kWh",
        "Lagging_kVarh",
        "Leading_kVarh",
        "Lagging_PF",
        "Leading_PF",
        "NSM",
    ]
    corr.index = short_names
    corr.columns = short_names

    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Matriks Korelasi Fitur Numerik (Tanpa Fitur Bocor CO2)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_report(summary: dict, out_path) -> None:
    lines = [
        "# Laporan EDA & Verifikasi Anti-Data Leakage (Milestone 1)",
        "",
        f"- **Dataset:** {summary['dataset_name']}",
        f"- **Jumlah Baris:** {summary['total_rows']:,} observasi (interval 15 menit)",
        f"- **Rentang Waktu:** `{summary['date_range']['start']}` s.d. `{summary['date_range']['end']}`",
        f"- **Missing Values:** {summary['data_quality']['total_missing_values']} | **Duplikat Baris:** {summary['data_quality']['duplicate_rows']}",
        "",
        "## 1. Audit Anti-Data Leakage",
        f"- **Kolom Dihapus:** `{', '.join(summary['leakage_audit']['dropped_columns'])}`",
        f"- **Korelasi Pearson `CO2(tCO2)` vs `Usage_kWh`:** `{summary['leakage_audit']['pearson_r_co2_vs_usage']}`",
        f"- **Faktor Emisi Empiris Dataset:** `{summary['leakage_audit']['empirical_co2_per_kwh_median_ton']}` tCO2/kWh (median pada baris CO2 > 0; rasio total `{summary['leakage_audit']['empirical_co2_per_kwh_ols_ton']}` tCO2/kWh)",
        f"- **Kesimpulan:** {summary['leakage_audit']['justification']}",
        "",
        "## 2. Pembagian Data (Chronological Split 80/20)",
        f"- **Data Latih (80%):** {summary['chronological_split']['train_rows']:,} baris (`{summary['chronological_split']['train_start']}` s.d. `{summary['chronological_split']['train_end']}`)",
        f"- **Data Uji Holdout (20%):** {summary['chronological_split']['test_rows']:,} baris (`{summary['chronological_split']['test_start']}` s.d. `{summary['chronological_split']['test_end']}`)",
        "",
        "## 3. Statistik Deskriptif Variabel Numerik",
        "| Variabel | Mean | Std | Min | Median | Max | Skewness |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for col, st in summary["descriptive_statistics"].items():
        lines.append(
            f"| `{col}` | {st['mean']:.4f} | {st['std']:.4f} | {st['min']:.4f} | {st['median']:.4f} | {st['max']:.4f} | {st['skewness']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Ringkasan Berdasarkan Load Type",
        "| Load Type | Jumlah | Persentase | Mean kWh | Median kWh | Max kWh |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for lt, info in summary["load_type_summary"].items():
        lines.append(
            f"| `{lt}` | {info['count']:,} | {info['percentage']:.2f}% | {info['mean_kwh']:.2f} | {info['median_kwh']:.2f} | {info['max_kwh']:.2f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_eda()
