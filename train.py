"""Single reproducible training entry point for the Spotter.ai freight-rate ML pipeline.

Runs:
1. Data validation & target checks
2. Expanding-window rolling chronological CV across Jul, Aug, Sep, Oct 2025
3. Critical ablation studies (quote_signal leakage/inversion/noise, negative weight, city OHE)
4. Model comparison & selection based on validation performance and generalization
5. Error analysis across equipment, distance, weight, time periods, and high-rate loads
6. Full refit on all 48,000 labeled rows and serialization to models/best_model.joblib
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATE_COL,
    FIGURES_DIR,
    HOLDOUT_CUTOFF_DATE,
    ID_COL,
    MODEL_BUNDLE_PATH,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TRAIN_DATA_PATH,
)
from src.evaluation import (
    build_error_reports,
    compute_core_metrics,
    compute_metrics,
    save_evaluation_figures,
)
from src.features import FreightFeatureEngineer
from src.models import DirectRateWrapper, RatePerMileWrapper, build_candidate_models
from src.preprocessing import build_tabular_preprocessor

# Expanding-window chronological folds (no future leakage in any fold)
CV_FOLDS = [
    ("2025-07", "2025-07-01", "2025-08-01", "Inverted"),
    ("2025-08", "2025-08-01", "2025-09-01", "Noise"),
    ("2025-09", "2025-09-01", "2025-10-01", "Leaky"),
    ("2025-10", "2025-10-01", "2025-11-01", "Inverted"),
]


def load_training_data(path: Path) -> pd.DataFrame:
    """Load and validate the labeled development dataset."""
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df["distance"] = pd.to_numeric(df["distance"], errors="coerce")

    valid_mask = df[DATE_COL].notna() & df[TARGET_COL].notna() & (df[TARGET_COL] > 0) & (df["distance"] > 0)
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        print(f"Dropped {dropped} rows with invalid date, distance, or target.")
    return df.loc[valid_mask].copy().reset_index(drop=True)


def run_rolling_cv(df: pd.DataFrame, models: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate all candidate models across the 4 expanding chronological folds."""
    fold_rows = []
    oct_predictions: dict[str, np.ndarray] = {}

    for model_name, model in models.items():
        print(f"\n--- Evaluating: {model_name} ---")
        t0 = time.time()
        for fold_label, val_start, val_end, qs_regime in CV_FOLDS:
            tr = df[df[DATE_COL] < val_start]
            va = df[(df[DATE_COL] >= val_start) & (df[DATE_COL] < val_end)]
            X_tr = tr.drop(columns=[ID_COL, TARGET_COL])
            y_tr = tr[TARGET_COL]
            X_va = va.drop(columns=[ID_COL, TARGET_COL])
            y_va = va[TARGET_COL]

            fitted = clone(model)
            fitted.fit(X_tr, y_tr)
            preds = fitted.predict(X_va)

            m = compute_metrics(y_va, preds)
            core = compute_core_metrics(va, y_va, preds)
            fold_rows.append(
                {
                    "Model": model_name,
                    "Fold_Month": fold_label,
                    "QS_Regime": qs_regime,
                    "Train_Rows": len(tr),
                    "Val_Rows": len(va),
                    **m,
                    **core,
                }
            )
            if fold_label == "2025-10":
                oct_predictions[model_name] = preds

        elapsed = time.time() - t0
        sub = [r for r in fold_rows if r["Model"] == model_name]
        mean_mae = float(np.mean([r["MAE"] for r in sub]))
        mean_rmse = float(np.mean([r["RMSE"] for r in sub]))
        mean_r2 = float(np.mean([r["R2"] for r in sub]))
        mean_core = float(np.mean([r["Core_MAE"] for r in sub]))
        print(f"  4-Fold Mean | MAE=${mean_mae:,.2f} | Core MAE=${mean_core:,.2f} | RMSE=${mean_rmse:,.2f} | R2={mean_r2:.4f} | ({elapsed:.1f}s)")

    rolling_df = pd.DataFrame(fold_rows)

    # Summary comparison combining 4-fold mean CV metrics + primary Oct holdout metrics
    oct_df = rolling_df[rolling_df["Fold_Month"] == "2025-10"].set_index("Model")
    agg = rolling_df.groupby("Model").agg(
        CV_Mean_MAE=("MAE", "mean"),
        CV_Std_MAE=("MAE", "std"),
        CV_Mean_Median_AE=("Median_AE", "mean"),
        CV_Mean_RMSE=("RMSE", "mean"),
        CV_Mean_R2=("R2", "mean"),
        CV_Mean_Core_MAE=("Core_MAE", "mean"),
        CV_Mean_Core_R2=("Core_R2", "mean"),
    )
    summary_df = agg.join(
        oct_df[["MAE", "Median_AE", "RMSE", "R2", "MAPE_pct", "Core_MAE", "Core_R2", "Normal_MAE", "High_Rate_MAE"]].rename(
            columns={
                "MAE": "Oct_MAE",
                "Median_AE": "Oct_Median_AE",
                "RMSE": "Oct_RMSE",
                "R2": "Oct_R2",
                "MAPE_pct": "Oct_MAPE_pct",
                "Normal_MAE": "Oct_Normal_MAE",
                "High_Rate_MAE": "Oct_High_Rate_MAE",
            }
        )
    ).reset_index()

    summary_df = summary_df.sort_values("CV_Mean_MAE", ascending=True).reset_index(drop=True)
    return rolling_df, summary_df, oct_predictions


def run_quote_signal_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Prove empirically why quote_signal must be excluded across all 3 regimes."""
    print("\n=== ABLATION 1: quote_signal (WITH vs WITHOUT) ===")
    rows = []
    for use_qs in [True, False]:
        fe = FreightFeatureEngineer(
            include_quote_signal=use_qs,
            include_city_names=False,
            handle_negative_weight="abs",
            seasonal_impute_market_index=True,
        )
        pre = build_tabular_preprocessor(
            scale_numeric=False,
            include_city_names=False,
            include_quote_signal=use_qs,
            dense_output=True,
        )
        model = RatePerMileWrapper(
            feature_engineer=fe,
            preprocessor=pre,
            estimator=HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=63,
                min_samples_leaf=25,
                l2_regularization=1.0,
                random_state=RANDOM_STATE,
            ),
            log_rpm=True,
        )
        for fold_label, val_start, val_end, qs_regime in CV_FOLDS:
            tr = df[df[DATE_COL] < val_start]
            va = df[(df[DATE_COL] >= val_start) & (df[DATE_COL] < val_end)]
            fitted = clone(model)
            fitted.fit(tr.drop(columns=[ID_COL, TARGET_COL]), tr[TARGET_COL])
            preds = fitted.predict(va.drop(columns=[ID_COL, TARGET_COL]))
            m = compute_metrics(va[TARGET_COL], preds)
            core = compute_core_metrics(va, va[TARGET_COL], preds)
            rows.append(
                {
                    "Use_Quote_Signal": use_qs,
                    "Fold_Month": fold_label,
                    "QS_Regime": qs_regime,
                    "MAE": m["MAE"],
                    "RMSE": m["RMSE"],
                    "R2": m["R2"],
                    "Core_MAE": core["Core_MAE"],
                }
            )
    ablation_df = pd.DataFrame(rows)
    print(ablation_df.to_string(index=False))
    return ablation_df


def run_negative_weight_and_city_ablations(df: pd.DataFrame) -> dict[str, list[dict]]:
    """Run targeted ablations on negative-weight handling and unseen-city generalization."""
    print("\n=== ABLATION 2: Negative weight handling (Oct Holdout) ===")
    tr = df[df[DATE_COL] < HOLDOUT_CUTOFF_DATE]
    va = df[df[DATE_COL] >= HOLDOUT_CUTOFF_DATE]
    neg_rows = []
    for mode in ["abs", "nan"]:
        fe = FreightFeatureEngineer(
            include_quote_signal=False,
            include_city_names=False,
            handle_negative_weight=mode,
            seasonal_impute_market_index=True,
        )
        pre = build_tabular_preprocessor(dense_output=True)
        model = RatePerMileWrapper(
            feature_engineer=fe,
            preprocessor=pre,
            estimator=HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=63,
                min_samples_leaf=25,
                random_state=RANDOM_STATE,
            ),
            log_rpm=True,
        )
        model.fit(tr.drop(columns=[ID_COL, TARGET_COL]), tr[TARGET_COL])
        preds = model.predict(va.drop(columns=[ID_COL, TARGET_COL]))
        m = compute_metrics(va[TARGET_COL], preds)
        neg_mask = (va["weight"] < 0).to_numpy()
        neg_mae = float(np.mean(np.abs(va[TARGET_COL].to_numpy()[neg_mask] - preds[neg_mask])))
        neg_rows.append({"Mode": mode, "Oct_MAE": round(m["MAE"], 2), "NegWeight_Subset_MAE": round(neg_mae, 2), "NegWeight_Count": int(neg_mask.sum())})
    print(pd.DataFrame(neg_rows).to_string(index=False))

    print("\n=== ABLATION 3: Unseen pickup city generalization (4-Fold GroupKFold on pickup) ===")
    gkf = GroupKFold(n_splits=4)
    city_rows = []
    for use_city in [False, True]:
        maes, cores = [], []
        for tr_idx, va_idx in gkf.split(df, df[TARGET_COL], groups=df["pickup"]):
            sub_tr, sub_va = df.iloc[tr_idx], df.iloc[va_idx]
            fe = FreightFeatureEngineer(
                include_quote_signal=False,
                include_city_names=use_city,
                handle_negative_weight="abs",
                seasonal_impute_market_index=True,
            )
            pre = build_tabular_preprocessor(include_city_names=use_city, dense_output=True)
            model = RatePerMileWrapper(
                feature_engineer=fe,
                preprocessor=pre,
                estimator=HistGradientBoostingRegressor(
                    loss="absolute_error",
                    learning_rate=0.05,
                    max_iter=200,
                    max_leaf_nodes=63,
                    min_samples_leaf=25,
                    random_state=RANDOM_STATE,
                ),
                log_rpm=True,
            )
            model.fit(sub_tr.drop(columns=[ID_COL, TARGET_COL]), sub_tr[TARGET_COL])
            preds = model.predict(sub_va.drop(columns=[ID_COL, TARGET_COL]))
            maes.append(compute_metrics(sub_va[TARGET_COL], preds)["MAE"])
            cores.append(compute_core_metrics(sub_va, sub_va[TARGET_COL], preds)["Core_MAE"])
        city_rows.append(
            {
                "Use_City_OHE": use_city,
                "GroupKFold_MAE": round(float(np.mean(maes)), 2),
                "GroupKFold_Core_MAE": round(float(np.mean(cores)), 2),
            }
        )
    print(pd.DataFrame(city_rows).to_string(index=False))

    return {"negative_weight_ablation": neg_rows, "unseen_city_ablation": city_rows}


def main() -> None:
    start_time = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading development dataset...")
    df = load_training_data(TRAIN_DATA_PATH)
    print(f"Loaded {len(df):,} valid rows | Date range: {df[DATE_COL].min().date()} to {df[DATE_COL].max().date()}")

    # 1. Rolling Chronological CV Model Comparison
    candidate_models = build_candidate_models(
        include_quote_signal=False,
        include_city_names=False,
        handle_negative_weight="abs",
        seasonal_impute_market_index=True,
    )
    rolling_df, summary_df, oct_predictions = run_rolling_cv(df, candidate_models)

    print("\n================ MODEL COMPARISON (Sorted by 4-Fold CV MAE) ================")
    display_cols = ["Model", "CV_Mean_MAE", "CV_Mean_Core_MAE", "CV_Mean_RMSE", "CV_Mean_R2", "Oct_MAE", "Core_MAE", "Oct_RMSE", "Oct_R2"]
    print(summary_df[display_cols].round(4).to_string(index=False))

    rolling_df.to_csv(REPORTS_DIR / "rolling_cv_results.csv", index=False)
    summary_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # 2. Ablations
    qs_ablation_df = run_quote_signal_ablation(df)
    qs_ablation_df.to_csv(REPORTS_DIR / "quote_signal_ablation.csv", index=False)

    extra_ablations = run_negative_weight_and_city_ablations(df)
    (REPORTS_DIR / "ablation_summary.json").write_text(json.dumps(extra_ablations, indent=2), encoding="utf-8")

    # 3. Select best model based on 4-fold rolling chronological CV Mean MAE
    best_model_name = str(summary_df.iloc[0]["Model"])
    best_cv_row = summary_df.iloc[0].to_dict()
    print(f"\nSelected Best Model: {best_model_name}")
    print(f"  4-Fold CV Mean MAE : ${best_cv_row['CV_Mean_MAE']:,.2f}")
    print(f"  4-Fold CV Mean RMSE: ${best_cv_row['CV_Mean_RMSE']:,.2f}")
    print(f"  4-Fold CV Mean R2  : {best_cv_row['CV_Mean_R2']:.4f}")
    print(f"  Oct Holdout MAE    : ${best_cv_row['Oct_MAE']:,.2f} (Core MAE: ${best_cv_row['Core_MAE']:,.2f})")

    # 4. Segmented Error Analysis on October Holdout (completely unseen future month)
    oct_df = df[df[DATE_COL] >= HOLDOUT_CUTOFF_DATE].copy()
    error_reports = build_error_reports(oct_df, oct_predictions[best_model_name])
    error_reports["equipment"].to_csv(REPORTS_DIR / "equipment_error_report.csv", index=False)
    error_reports["distance"].to_csv(REPORTS_DIR / "distance_error_report.csv", index=False)
    error_reports["weight"].to_csv(REPORTS_DIR / "weight_error_report.csv", index=False)
    error_reports["temporal"].to_csv(REPORTS_DIR / "temporal_error_report.csv", index=False)
    error_reports["high_rate"].to_csv(REPORTS_DIR / "high_rate_error_report.csv", index=False)
    error_reports["audit"].to_csv(REPORTS_DIR / "test_predictions_audit.csv", index=False)

    print("\n--- October Holdout Error by Equipment ---")
    print(error_reports["equipment"].round(2).to_string(index=False))
    print("\n--- October Holdout Error by Distance ---")
    print(error_reports["distance"].round(2).to_string(index=False))
    print("\n--- October Holdout Error by Weight ---")
    print(error_reports["weight"].round(2).to_string(index=False))

    # 5. Refit selected best model on ALL 48,000 labeled rows for production inference
    print(f"\nRefitting {best_model_name} on all {len(df):,} labeled rows...")
    final_model = clone(candidate_models[best_model_name])
    X_all = df.drop(columns=[ID_COL, TARGET_COL])
    y_all = df[TARGET_COL]
    final_model.fit(X_all, y_all)

    # Record metadata & versions
    metadata = {
        "best_model_name": best_model_name,
        "training_rows": int(len(df)),
        "train_date_min": str(df[DATE_COL].min().date()),
        "train_date_max": str(df[DATE_COL].max().date()),
        "random_state": RANDOM_STATE,
        "holdout_cutoff_date": HOLDOUT_CUTOFF_DATE,
        "exclude_quote_signal": True,
        "handle_negative_weight": "abs",
        "seasonal_impute_market_index": True,
        "include_city_names": False,
        "feature_names_out": list(final_model.fe_.feature_names_out_),
        "cv_metrics": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in best_cv_row.items()},
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "trained_at_seconds": round(time.time() - start_time, 2),
    }

    bundle = {"model": final_model, "metadata": metadata}
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 6. Save evaluation charts
    save_evaluation_figures(summary_df, qs_ablation_df, error_reports, None, FIGURES_DIR)

    print(f"\nSaved model bundle : {MODEL_BUNDLE_PATH} ({MODEL_BUNDLE_PATH.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Saved metadata     : {MODEL_METADATA_PATH}")
    print(f"Total elapsed time : {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()
