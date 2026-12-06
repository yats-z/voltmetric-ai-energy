"""Milestone 2 — Comparative ML Experiment (6 Algorithms x 2 Scenarios), Optuna, Wilcoxon, & SHAP.

Evaluates 12 model configurations on the UCI Steel Industry Energy Consumption dataset
under a strict Anti-Data-Leakage & Chronological Split (80/20) protocol:

Algorithms (6):
  1. Ridge Regression (Linear Baseline)
  2. Random Forest (Bagging Ensemble)
  3. XGBoost (Gradient Boosting)
  4. LightGBM (Histogram Gradient Boosting)
  5. CatBoost (Symmetric Tree Boosting)
  6. MLP Regressor (Neural Network)

Scenarios (2):
  - S1_Baseline: 8 base non-leakage features + default hyperparameters
  - S2_Optimized: 8 base + 10 cyclical/electrical engineered features + Optuna TPE Tuning
"""

from __future__ import annotations

import argparse
import io
import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.config import (
    DATE_COL,
    MODELS_DIR,
    N_CV_SPLITS,
    RANDOM_SEED,
    RAW_CSV_PATH,
    REPORTS_DIR,
    TARGET_COL,
    TRAIN_RATIO,
)
from src.preprocessing import (
    chronological_train_test_split,
    get_scenario_feature_lists,
    prepare_clean_dataset,
)

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, R2, sMAPE (all rows), and safe MAPE (y_true >= 1.0 kWh)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    # Safe MAPE on rows with meaningful load (>= 1.0 kWh) to avoid 0-division distortion
    mask = y_true >= 1.0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

    # Symmetric MAPE across all rows
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-6)
    smape = float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape_pct": round(mape, 4),
        "smape_pct": round(smape, 4),
        "r2": round(r2, 6),
    }


def make_preprocessor(num_cols: list[str], cat_cols: list[str], scale_numeric: bool) -> ColumnTransformer:
    """Build deterministic ColumnTransformer for numeric & categorical features."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_estimator(algo_name: str, params: dict[str, Any] | None = None):
    """Instantiate one of the 6 compared ML regressors with reproducible seed."""
    p = dict(params or {})
    if algo_name == "Ridge":
        return Ridge(random_state=RANDOM_SEED, **p)
    if algo_name == "RandomForest":
        defaults = {"n_estimators": 150, "random_state": RANDOM_SEED, "n_jobs": -1}
        defaults.update(p)
        return RandomForestRegressor(**defaults)
    if algo_name == "XGBoost":
        defaults = {
            "n_estimators": 200,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "tree_method": "hist",
        }
        defaults.update(p)
        return XGBRegressor(**defaults)
    if algo_name == "LightGBM":
        defaults = {
            "n_estimators": 200,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        defaults.update(p)
        return LGBMRegressor(**defaults)
    if algo_name == "CatBoost":
        defaults = {
            "iterations": 300,
            "random_seed": RANDOM_SEED,
            "verbose": 0,
            "allow_writing_files": False,
            "thread_count": -1,
        }
        defaults.update(p)
        return CatBoostRegressor(**defaults)
    if algo_name == "MLP":
        defaults = {
            "hidden_layer_sizes": (64, 32),
            "max_iter": 250,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 12,
            "random_state": RANDOM_SEED,
        }
        defaults.update(p)
        return MLPRegressor(**defaults)
    raise ValueError(f"Unknown algorithm: {algo_name}")


def needs_scaling(algo_name: str) -> bool:
    return algo_name in {"Ridge", "MLP"}


def tune_with_optuna(
    algo_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    n_trials: int,
) -> tuple[dict[str, Any], float]:
    """Run Optuna TPE hyperparameter optimization using 3-fold TimeSeriesSplit CV."""
    tscv = TimeSeriesSplit(n_splits=3)
    scale_num = needs_scaling(algo_name)

    def objective(trial: optuna.Trial) -> float:
        if algo_name == "Ridge":
            params = {"alpha": trial.suggest_float("alpha", 1e-3, 500.0, log=True)}
        elif algo_name == "RandomForest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 260, step=40),
                "max_depth": trial.suggest_int("max_depth", 10, 28),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
                "max_features": trial.suggest_float("max_features", 0.55, 1.0),
            }
        elif algo_name == "XGBoost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.16, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            }
        elif algo_name == "LightGBM":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 550, step=50),
                "num_leaves": trial.suggest_int("num_leaves", 20, 96),
                "max_depth": trial.suggest_int("max_depth", 5, 14),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.16, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            }
        elif algo_name == "CatBoost":
            params = {
                "iterations": trial.suggest_int("iterations", 250, 650, step=50),
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.18, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 12.0),
            }
        elif algo_name == "MLP":
            arch_choice = trial.suggest_categorical("arch", ["64_32", "128_64", "128_64_32", "96_48"])
            arch_map = {
                "64_32": (64, 32),
                "128_64": (128, 64),
                "128_64_32": (128, 64, 32),
                "96_48": (96, 48),
            }
            params = {
                "hidden_layer_sizes": arch_map[arch_choice],
                "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
                "learning_rate_init": trial.suggest_float("learning_rate_init", 5e-4, 8e-3, log=True),
            }
        else:
            params = {}

        fold_rmses = []
        for tr_idx, val_idx in tscv.split(X_train):
            pipe = Pipeline([
                ("prep", make_preprocessor(num_cols, cat_cols, scale_num)),
                ("model", build_estimator(algo_name, params)),
            ])
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            pred = pipe.predict(X_train.iloc[val_idx])
            fold_rmses.append(float(root_mean_squared_error(y_train[val_idx], pred)))

        return float(np.mean(fold_rmses))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    tune_sec = time.perf_counter() - t0

    best_params = dict(study.best_params)
    if algo_name == "MLP" and "arch" in best_params:
        arch_map = {
            "64_32": (64, 32),
            "128_64": (128, 64),
            "128_64_32": (128, 64, 32),
            "96_48": (96, 48),
        }
        best_params["hidden_layer_sizes"] = arch_map[best_params.pop("arch")]

    return best_params, round(tune_sec, 3)


def evaluate_model_config(
    algo_name: str,
    scenario: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    params: dict[str, Any] | None = None,
    tune_time_sec: float = 0.0,
) -> tuple[dict[str, Any], Pipeline, np.ndarray]:
    """Run 5-Fold TimeSeriesSplit CV, fit on full train, benchmark holdout & latency."""
    scale_num = needs_scaling(algo_name)
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)

    # 1. 5-Fold TimeSeriesSplit Cross-Validation on Training Set
    cv_rmses = []
    cv_r2s = []
    for tr_idx, val_idx in tscv.split(X_train):
        cv_pipe = Pipeline([
            ("prep", make_preprocessor(num_cols, cat_cols, scale_num)),
            ("model", build_estimator(algo_name, params)),
        ])
        cv_pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        val_pred = np.clip(cv_pipe.predict(X_train.iloc[val_idx]), 0.0, None)
        cv_rmses.append(float(root_mean_squared_error(y_train[val_idx], val_pred)))
        cv_r2s.append(float(r2_score(y_train[val_idx], val_pred)))

    # 2. Fit final model on complete chronological training set
    final_pipe = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, scale_num)),
        ("model", build_estimator(algo_name, params)),
    ])
    t_fit_start = time.perf_counter()
    final_pipe.fit(X_train, y_train)
    train_time_sec = time.perf_counter() - t_fit_start

    # 3. Holdout chronological test predictions & batch latency
    t_batch_start = time.perf_counter()
    y_pred = np.clip(final_pipe.predict(X_test), 0.0, None)
    batch_latency_ms = (time.perf_counter() - t_batch_start) * 1000.0

    # 4. Single-request inference latency benchmark (median over 50 calls after warmup)
    sample_row = X_test.iloc[[0]]
    _ = final_pipe.predict(sample_row)
    single_times_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = final_pipe.predict(sample_row)
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)
    single_latency_ms = float(np.median(single_times_ms))

    # 5. Serialized model size (MB) via in-memory buffer (Windows-safe)
    buf = io.BytesIO()
    joblib.dump(final_pipe, buf, compress=3)
    model_size_mb = buf.tell() / (1024 * 1024)

    holdout_metrics = compute_metrics(y_test, y_pred)
    model_id = f"{algo_name}__{scenario}"

    record = {
        "model_id": model_id,
        "algorithm": algo_name,
        "scenario": scenario,
        "feature_count_raw": len(num_cols) + len(cat_cols),
        "cv_rmse_mean": round(float(np.mean(cv_rmses)), 4),
        "cv_rmse_std": round(float(np.std(cv_rmses)), 4),
        "cv_r2_mean": round(float(np.mean(cv_r2s)), 6),
        **holdout_metrics,
        "train_time_sec": round(train_time_sec, 3),
        "tune_time_sec": round(tune_time_sec, 3),
        "inference_latency_single_ms": round(single_latency_ms, 3),
        "inference_latency_batch_ms": round(batch_latency_ms, 2),
        "model_size_mb": round(model_size_mb, 3),
        "hyperparameters": _json_safe(params or {}),
    }
    return record, final_pipe, y_pred


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def run_wilcoxon_tests(
    y_test: np.ndarray,
    predictions: dict[str, np.ndarray],
    best_model_id: str,
    algorithms: list[str],
) -> dict[str, Any]:
    """Run paired Wilcoxon Signed-Rank tests on holdout absolute errors."""
    abs_errors = {mid: np.abs(y_test - pred) for mid, pred in predictions.items()}

    # 1. Best overall model vs every other model
    vs_best = []
    best_err = abs_errors[best_model_id]
    for mid, err in abs_errors.items():
        if mid == best_model_id:
            continue
        diff = err - best_err  # > 0 means best_model has smaller error
        if np.allclose(diff, 0.0):
            stat, p_val = 0.0, 1.0
        else:
            stat, p_val = wilcoxon(best_err, err, alternative="two-sided")
        win_rate = float(np.mean(best_err < err) * 100.0)
        vs_best.append({
            "best_model": best_model_id,
            "compared_model": mid,
            "statistic": round(float(stat), 2),
            "p_value": float(p_val),
            "significant_at_0_05": bool(p_val < 0.05),
            "best_model_win_rate_pct": round(win_rate, 2),
            "mean_abs_error_reduction_kwh": round(float(np.mean(err) - np.mean(best_err)), 4),
        })

    # Holm-Bonferroni correction
    vs_best.sort(key=lambda r: r["p_value"])
    m = len(vs_best)
    running_max = 0.0
    for idx, row in enumerate(vs_best):
        adj = min(1.0, row["p_value"] * (m - idx))
        running_max = max(running_max, adj)
        row["p_value_holm"] = float(running_max)
        row["significant_holm_0_05"] = bool(running_max < 0.05)

    # 2. Scenario impact per algorithm: S1_Baseline vs S2_Optimized
    s1_vs_s2 = []
    for algo in algorithms:
        m1 = f"{algo}__S1_Baseline"
        m2 = f"{algo}__S2_Optimized"
        e1, e2 = abs_errors[m1], abs_errors[m2]
        if np.allclose(e1 - e2, 0.0):
            stat, p_val = 0.0, 1.0
        else:
            stat, p_val = wilcoxon(e1, e2, alternative="two-sided")
        delta_mae = float(np.mean(e1) - np.mean(e2))
        s1_vs_s2.append({
            "algorithm": algo,
            "baseline_mae": round(float(np.mean(e1)), 4),
            "optimized_mae": round(float(np.mean(e2)), 4),
            "mae_improvement_kwh": round(delta_mae, 4),
            "s2_better": bool(delta_mae > 0),
            "statistic": round(float(stat), 2),
            "p_value": float(p_val),
            "significant_at_0_05": bool(p_val < 0.05),
        })

    return {
        "test_name": "Wilcoxon Signed-Rank Test (paired holdout absolute errors, n=7,008)",
        "alpha": 0.05,
        "best_vs_others": vs_best,
        "scenario_s1_vs_s2_by_algorithm": s1_vs_s2,
    }


def compute_and_save_shap(
    best_pipe: Pipeline,
    best_algo: str,
    X_test: pd.DataFrame,
    max_samples: int = 1000,
) -> dict[str, Any]:
    """Compute global SHAP values for the winning model and save summary + plotting payload."""
    prep = best_pipe.named_steps["prep"]
    model = best_pipe.named_steps["model"]

    sample_df = X_test.sample(n=min(max_samples, len(X_test)), random_state=RANDOM_SEED)
    X_trans = prep.transform(sample_df)
    feature_names = list(prep.get_feature_names_out())

    if best_algo in {"RandomForest", "XGBoost", "LightGBM", "CatBoost"}:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_trans)
        base_value = float(np.ravel(explainer.expected_value)[0])
    else:
        bg = shap.kmeans(X_trans, 40)
        explainer = shap.KernelExplainer(model.predict, bg)
        shap_vals = explainer.shap_values(X_trans[:200])
        X_trans = X_trans[:200]
        base_value = float(np.ravel(explainer.expected_value)[0])

    shap_vals = np.asarray(shap_vals, dtype=float)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)

    ranking = []
    for fname, m_abs, m_signed in zip(feature_names, mean_abs, mean_signed):
        ranking.append({
            "feature": fname,
            "mean_abs_shap": round(float(m_abs), 4),
            "mean_signed_shap": round(float(m_signed), 4),
        })
    ranking.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # Save payload for thesis chart plotting
    np.savez_compressed(
        MODELS_DIR / "best_model_shap_payload.npz",
        shap_values=shap_vals,
        X_transformed=X_trans,
        feature_names=np.array(feature_names, dtype=object),
        base_value=np.array([base_value]),
    )

    return {
        "explainer_type": type(explainer).__name__,
        "samples_explained": int(len(X_trans)),
        "base_value_kwh": round(base_value, 4),
        "global_feature_importance": ranking,
    }


def write_markdown_comparison_report(
    results: list[dict[str, Any]],
    wilcoxon_res: dict[str, Any],
    shap_summary: dict[str, Any],
    best_record: dict[str, Any],
    out_path: Path,
) -> None:
    """Export a thesis-ready Markdown report (Bab 4.2 & 4.3)."""
    lines = [
        "# Hasil Eksperimen Komparasi Model Machine Learning (Milestone 2)",
        "",
        f"- **Model Terbaik (Holdout RMSE Terendah):** `{best_record['model_id']}`",
        f"- **Performa Holdout:** RMSE = `{best_record['rmse']:.4f} kWh`, MAE = `{best_record['mae']:.4f} kWh`, $R^2$ = `{best_record['r2']:.6f}`, sMAPE = `{best_record['smape_pct']:.2f}%`",
        f"- **Efisiensi Deployment:** Latensi Tunggal = `{best_record['inference_latency_single_ms']:.3f} ms`, Ukuran Model = `{best_record['model_size_mb']:.3f} MB`",
        "",
        "## 1. Tabel Komparasi 12 Konfigurasi (6 Algoritma × 2 Skenario)",
        "| Rank | Algoritma | Skenario | CV RMSE (5-Fold) | Holdout RMSE | Holdout MAE | sMAPE (%) | $R^2$ | Train (s) | Latensi (ms) | Size (MB) |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, r in enumerate(results, start=1):
        lines.append(
            f"| {rank} | **{r['algorithm']}** | `{r['scenario']}` | {r['cv_rmse_mean']:.4f} ± {r['cv_rmse_std']:.4f} | "
            f"**{r['rmse']:.4f}** | {r['mae']:.4f} | {r['smape_pct']:.2f}% | {r['r2']:.5f} | "
            f"{r['train_time_sec']:.2f} | {r['inference_latency_single_ms']:.3f} | {r['model_size_mb']:.3f} |"
        )

    lines.extend([
        "",
        "## 2. Uji Signifikansi Statistik — Dampak Feature Engineering & Optuna (S1 vs S2)",
        "| Algoritma | MAE Baseline (S1) | MAE Optimized (S2) | Penurunan MAE (kWh) | p-value (Wilcoxon) | Signifikan ($p < 0.05$) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: |",
    ])
    for row in wilcoxon_res["scenario_s1_vs_s2_by_algorithm"]:
        sig = "Ya" if row["significant_at_0_05"] else "Tidak"
        lines.append(
            f"| {row['algorithm']} | {row['baseline_mae']:.4f} | {row['optimized_mae']:.4f} | "
            f"{row['mae_improvement_kwh']:+.4f} | {row['p_value']:.3e} | {sig} |"
        )

    lines.extend([
        "",
        f"## 3. Uji Signifikansi Statistik — Model Terbaik (`{best_record['model_id']}`) vs Model Lainnya",
        "| Model Pembanding | Win Rate Model Terbaik (%) | Penurunan MAE (kWh) | p-value (Holm) | Signifikan |",
        "| :--- | ---: | ---: | ---: | :---: |",
    ])
    for row in wilcoxon_res["best_vs_others"]:
        sig = "Ya" if row["significant_holm_0_05"] else "Tidak"
        lines.append(
            f"| `{row['compared_model']}` | {row['best_model_win_rate_pct']:.2f}% | "
            f"{row['mean_abs_error_reduction_kwh']:+.4f} | {row['p_value_holm']:.3e} | {sig} |"
        )

    lines.extend([
        "",
        "## 4. Top-10 Fitur Paling Berpengaruh (Global SHAP — Model Terbaik)",
        "| Rank | Fitur | Mean \\|SHAP\\| (kWh) | Mean Signed SHAP (kWh) |",
        "| ---: | :--- | ---: | ---: |",
    ])
    for idx, feat in enumerate(shap_summary["global_feature_importance"][:10], start=1):
        lines.append(
            f"| {idx} | `{feat['feature']}` | {feat['mean_abs_shap']:.4f} | {feat['mean_signed_shap']:+.4f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VoltMetric AI comparative ML experiment.")
    parser.add_argument("--trials-fast", type=int, default=14, help="Optuna trials for Ridge/XGB/LGBM")
    parser.add_argument("--trials-heavy", type=int, default=8, help="Optuna trials for RF/CatBoost/MLP")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading cleaned dataset with Anti-Data-Leakage & Chronological Split (80/20)...")
    df_clean, leakage_audit = prepare_clean_dataset(RAW_CSV_PATH)
    train_df, test_df = chronological_train_test_split(df_clean, TRAIN_RATIO)
    s1_num, s2_num, cat_cols, _ = get_scenario_feature_lists()

    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    algorithms = ["Ridge", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "MLP"]
    trial_budget = {
        "Ridge": args.trials_fast,
        "XGBoost": args.trials_fast,
        "LightGBM": args.trials_fast,
        "RandomForest": args.trials_heavy,
        "CatBoost": args.trials_heavy,
        "MLP": args.trials_heavy,
    }

    results: list[dict[str, Any]] = []
    fitted_pipes: dict[str, Pipeline] = {}
    holdout_preds: dict[str, np.ndarray] = {}

    print("[2/5] Training & evaluating 6 algorithms x 2 scenarios (12 configurations)...")
    for algo in algorithms:
        # Scenario 1: Baseline features + default hyperparameters
        print(f"  -> {algo} [S1_Baseline] ...")
        rec_s1, pipe_s1, pred_s1 = evaluate_model_config(
            algo_name=algo,
            scenario="S1_Baseline",
            X_train=train_df[s1_num + cat_cols],
            y_train=y_train,
            X_test=test_df[s1_num + cat_cols],
            y_test=y_test,
            num_cols=s1_num,
            cat_cols=cat_cols,
        )
        results.append(rec_s1)
        fitted_pipes[rec_s1["model_id"]] = pipe_s1
        holdout_preds[rec_s1["model_id"]] = pred_s1
        print(
            f"     RMSE={rec_s1['rmse']:.4f} | MAE={rec_s1['mae']:.4f} | R2={rec_s1['r2']:.5f} | "
            f"Latency={rec_s1['inference_latency_single_ms']:.3f} ms"
        )

        # Scenario 2: Engineered features + Optuna TPE Hyperparameter Optimization
        n_trials = trial_budget[algo]
        print(f"  -> {algo} [S2_Optimized] (Optuna {n_trials} trials) ...")
        best_params, tune_sec = tune_with_optuna(
            algo_name=algo,
            X_train=train_df[s2_num + cat_cols],
            y_train=y_train,
            num_cols=s2_num,
            cat_cols=cat_cols,
            n_trials=n_trials,
        )
        rec_s2, pipe_s2, pred_s2 = evaluate_model_config(
            algo_name=algo,
            scenario="S2_Optimized",
            X_train=train_df[s2_num + cat_cols],
            y_train=y_train,
            X_test=test_df[s2_num + cat_cols],
            y_test=y_test,
            num_cols=s2_num,
            cat_cols=cat_cols,
            params=best_params,
            tune_time_sec=tune_sec,
        )
        results.append(rec_s2)
        fitted_pipes[rec_s2["model_id"]] = pipe_s2
        holdout_preds[rec_s2["model_id"]] = pred_s2
        print(
            f"     RMSE={rec_s2['rmse']:.4f} | MAE={rec_s2['mae']:.4f} | R2={rec_s2['r2']:.5f} | "
            f"Tune={tune_sec:.1f}s | Latency={rec_s2['inference_latency_single_ms']:.3f} ms"
        )

    # Sort all 12 configurations by Holdout RMSE ascending
    results.sort(key=lambda r: r["rmse"])
    best_record = results[0]
    best_model_id = best_record["model_id"]
    best_pipe = fitted_pipes[best_model_id]

    print(f"\n[3/5] Best overall model: {best_model_id} (RMSE={best_record['rmse']:.4f} kWh, R2={best_record['r2']:.6f})")
    print("[4/5] Running paired Wilcoxon Signed-Rank statistical tests & SHAP explainability...")
    wilcoxon_res = run_wilcoxon_tests(y_test, holdout_preds, best_model_id, algorithms)

    best_features = (s2_num + cat_cols) if best_record["scenario"] == "S2_Optimized" else (s1_num + cat_cols)
    shap_summary = compute_and_save_shap(best_pipe, best_record["algorithm"], test_df[best_features])

    # Persist winning model & metadata for FastAPI deployment
    print("[5/5] Exporting best model, prediction parquet, and research reports...")
    joblib.dump(best_pipe, MODELS_DIR / "best_model.joblib", compress=3)

    best_metadata = {
        "best_model": best_record,
        "uses_engineered_features": best_record["scenario"] == "S2_Optimized",
        "required_input_columns": s1_num + cat_cols,
        "model_feature_columns": best_features,
        "leakage_audit": leakage_audit,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "shap_summary": shap_summary,
    }
    (MODELS_DIR / "best_model_metadata.json").write_text(
        json.dumps(best_metadata, indent=2), encoding="utf-8"
    )

    # Persist full comparison report JSON + CSV + Markdown
    full_report = {
        "protocol": {
            "dataset": "UCI Steel Industry Energy Consumption (ID: 851)",
            "split": f"Chronological {int(TRAIN_RATIO * 100)}/{int((1 - TRAIN_RATIO) * 100)}",
            "cv_strategy": f"TimeSeriesSplit ({N_CV_SPLITS}-Fold)",
            "random_seed": RANDOM_SEED,
            "anti_leakage": leakage_audit,
        },
        "best_model": best_record,
        "comparison_results": results,
        "wilcoxon_tests": wilcoxon_res,
        "shap_summary": shap_summary,
    }
    (REPORTS_DIR / "comparison_results.json").write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(results).drop(columns=["hyperparameters"]).to_csv(
        REPORTS_DIR / "comparison_table.csv", index=False
    )
    write_markdown_comparison_report(
        results, wilcoxon_res, shap_summary, best_record, REPORTS_DIR / "comparison_report.md"
    )

    # Save holdout actual vs predicted table for thesis charts & dashboard
    pred_df = pd.DataFrame({
        DATE_COL: test_df[DATE_COL],
        "Load_Type": test_df["Load_Type"],
        "actual_kwh": y_test,
    })
    for mid, preds in holdout_preds.items():
        pred_df[mid] = preds
    pred_df.to_parquet(REPORTS_DIR / "holdout_predictions.parquet", index=False)

    print(f"[OK] Experiment complete! Saved artifacts in {MODELS_DIR} and {REPORTS_DIR}")


if __name__ == "__main__":
    main()
