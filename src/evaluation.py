"""Evaluation metrics, rolling chronological CV, and segmented error analysis."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import HIGH_RATE_THRESHOLD

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9DAFB3",
        "axes.grid": True,
        "grid.color": "#E2E8EA",
        "grid.linewidth": 0.7,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    }
)


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series, high_threshold: float = HIGH_RATE_THRESHOLD) -> dict[str, float]:
    """Compute regression metrics overall and split across normal vs high-rate regimes."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.maximum(np.asarray(y_pred, dtype=float), 0.01)

    mae = float(mean_absolute_error(actual, pred))
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    r2 = float(r2_score(actual, pred))
    medae = float(np.median(np.abs(actual - pred)))
    mape = float(np.mean(np.abs(actual - pred) / np.clip(actual, 1.0, None)) * 100.0)

    normal_mask = actual < high_threshold
    high_mask = actual >= high_threshold
    normal_mae = float(mean_absolute_error(actual[normal_mask], pred[normal_mask])) if normal_mask.any() else float("nan")
    high_mae = float(mean_absolute_error(actual[high_mask], pred[high_mask])) if high_mask.any() else float("nan")

    # Also report metrics excluding the ~1.4% random extreme RPM outlier spikes (>3.5 or <1.2)
    return {
        "MAE": mae,
        "Median_AE": medae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE_pct": mape,
        "Normal_MAE": normal_mae,
        "High_Rate_MAE": high_mae,
        "High_Rate_Count": int(high_mask.sum()),
    }


def compute_core_metrics(df_eval: pd.DataFrame, y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute metrics on the core non-spike regime (1.2 <= RPM <= 3.5)."""
    dist = df_eval["distance"].to_numpy(dtype=float)
    actual = np.asarray(y_true, dtype=float)
    pred = np.maximum(np.asarray(y_pred, dtype=float), 0.01)
    rpm = actual / dist
    core = (rpm >= 1.2) & (rpm <= 3.5)
    if not core.any():
        return {"Core_MAE": float("nan"), "Core_RMSE": float("nan"), "Core_R2": float("nan")}
    return {
        "Core_MAE": float(mean_absolute_error(actual[core], pred[core])),
        "Core_RMSE": float(np.sqrt(mean_squared_error(actual[core], pred[core]))),
        "Core_R2": float(r2_score(actual[core], pred[core])),
    }


def build_error_reports(test_df: pd.DataFrame, y_pred: np.ndarray) -> dict[str, pd.DataFrame]:
    """Create detailed residual and error breakdowns across key operational slices."""
    err = test_df[["load_id", "date", "pickup", "delivery", "distance", "equipment", "weight", "market_index", "posted_rate"]].copy()
    err["date"] = pd.to_datetime(err["date"])
    err["predicted_rate"] = np.maximum(np.asarray(y_pred, dtype=float), 0.01)
    err["residual"] = err["posted_rate"] - err["predicted_rate"]
    err["absolute_error"] = err["residual"].abs()
    err["percentage_error"] = (err["absolute_error"] / err["posted_rate"].clip(lower=1.0)) * 100.0
    err["abs_weight"] = pd.to_numeric(err["weight"], errors="coerce").abs()

    equipment_report = (
        err.groupby("equipment", observed=True)
        .agg(
            Count=("absolute_error", "count"),
            MAE=("absolute_error", "mean"),
            Median_AE=("absolute_error", "median"),
            RMSE=("residual", lambda s: float(np.sqrt(np.mean(s**2)))),
            MAPE_pct=("percentage_error", "mean"),
            Mean_Bias=("residual", "mean"),
        )
        .reset_index()
    )

    err["distance_group"] = pd.cut(
        err["distance"],
        bins=[0, 500, 1000, 2000, 4000, np.inf],
        labels=["0-500", "500-1000", "1000-2000", "2000-4000", "4000+"],
    )
    distance_report = (
        err.groupby("distance_group", observed=False)
        .agg(
            Count=("absolute_error", "count"),
            MAE=("absolute_error", "mean"),
            Median_AE=("absolute_error", "median"),
            RMSE=("residual", lambda s: float(np.sqrt(np.mean(s**2))) if len(s) else np.nan),
            MAPE_pct=("percentage_error", "mean"),
            Mean_Bias=("residual", "mean"),
        )
        .reset_index()
    )

    err["weight_group"] = pd.cut(
        err["abs_weight"],
        bins=[0, 20000, 30000, 40000, np.inf],
        labels=["0-20k", "20k-30k", "30k-40k", "40k+"],
    )
    weight_report = (
        err.groupby("weight_group", observed=False)
        .agg(
            Count=("absolute_error", "count"),
            MAE=("absolute_error", "mean"),
            Median_AE=("absolute_error", "median"),
            MAPE_pct=("percentage_error", "mean"),
            Mean_Bias=("residual", "mean"),
        )
        .reset_index()
    )

    err["period"] = err["date"].dt.to_period("W").astype(str)
    temporal_report = (
        err.groupby("period", observed=True)
        .agg(
            Count=("absolute_error", "count"),
            MAE=("absolute_error", "mean"),
            Median_AE=("absolute_error", "median"),
            Mean_Actual=("posted_rate", "mean"),
            Mean_Pred=("predicted_rate", "mean"),
            Mean_Bias=("residual", "mean"),
        )
        .reset_index()
    )

    high_rate_report = err[err["posted_rate"] >= HIGH_RATE_THRESHOLD].sort_values("absolute_error", ascending=False).copy()

    return {
        "audit": err,
        "equipment": equipment_report,
        "distance": distance_report,
        "weight": weight_report,
        "temporal": temporal_report,
        "high_rate": high_rate_report,
    }


def save_evaluation_figures(
    comparison_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    error_reports: dict[str, pd.DataFrame],
    december_df: pd.DataFrame | None,
    out_dir,
) -> None:
    """Save clean model comparison, ablation, and residual diagnostic charts."""
    # 1. Model comparison chart (CV Mean MAE & October Holdout MAE)
    comp = comparison_df.sort_values("CV_Mean_MAE", ascending=True).copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)
    y_pos = np.arange(len(comp))
    colors = ["#064A56" if i == 0 else "#4F8A96" for i in range(len(comp))]
    axes[0].barh(y_pos, comp["CV_Mean_MAE"], color=colors)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(comp["Model"], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Rolling CV MAE ($)")
    axes[0].set_title("Rolling Chronological CV Mean MAE (Jul–Oct)")
    for i, v in enumerate(comp["CV_Mean_MAE"]):
        axes[0].text(v + 3, i, f"${v:,.1f}", va="center", fontsize=8.3)

    axes[1].barh(y_pos, comp["Core_MAE"], color=colors)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(comp["Model"], fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("October Holdout Core MAE ($)")
    axes[1].set_title("Oct Holdout Core MAE (excl. extreme spikes)")
    for i, v in enumerate(comp["Core_MAE"]):
        axes[1].text(v + 2, i, f"${v:,.1f}", va="center", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(out_dir / "09_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. quote_signal ablation chart
    if not ablation_df.empty:
        fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=160)
        months = ablation_df["Fold_Month"].unique()
        x = np.arange(len(months))
        width = 0.35
        with_qs = ablation_df[ablation_df["Use_Quote_Signal"] == True].set_index("Fold_Month").loc[months, "MAE"]
        no_qs = ablation_df[ablation_df["Use_Quote_Signal"] == False].set_index("Fold_Month").loc[months, "MAE"]
        b1 = ax.bar(x - width / 2, with_qs.values, width, label="WITH quote_signal (contaminated)", color="#B22222")
        b2 = ax.bar(x + width / 2, no_qs.values, width, label="WITHOUT quote_signal (clean)", color="#064A56")
        ax.bar_label(b1, fmt="$%.0f", padding=3, fontsize=8.5)
        ax.bar_label(b2, fmt="$%.0f", padding=3, fontsize=8.5)
        labels = [
            f"{m}\n({ablation_df.loc[ablation_df['Fold_Month'] == m, 'QS_Regime'].iloc[0]})"
            for m in months
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Validation MAE ($)")
        ax.set_title("Ablation: Impact of Dropping quote_signal Across All Three Regimes")
        ax.set_ylim(0, max(with_qs.max(), no_qs.max()) * 1.22)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "10_quote_signal_ablation.png", bbox_inches="tight")
        plt.close(fig)

    # 3. Residual diagnostics on October holdout
    audit = error_reports["audit"]
    eq_rep = error_reports["equipment"]
    dist_rep = error_reports["distance"]
    dist_rep = dist_rep[dist_rep["Count"] > 0]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=160)
    # Actual vs Predicted (clipped at 7500 for readability, note spikes)
    normal = audit[audit["posted_rate"] < 7500]
    axes[0, 0].scatter(normal["posted_rate"], normal["predicted_rate"], s=6, alpha=0.2, color="#064A56")
    lim = float(max(normal["posted_rate"].max(), normal["predicted_rate"].max()))
    axes[0, 0].plot([0, lim], [0, lim], color="#D95F02", linestyle="--", linewidth=1.5)
    axes[0, 0].set_title("Actual vs Predicted Rate (Oct Holdout, <$7,500)")
    axes[0, 0].set_xlabel("Actual posted_rate ($)")
    axes[0, 0].set_ylabel("Predicted rate ($)")

    # Residuals vs Distance
    axes[0, 1].scatter(normal["distance"], normal["residual"], s=6, alpha=0.2, color="#1F7A8C")
    axes[0, 1].axhline(0, color="#D95F02", linestyle="--", linewidth=1.3)
    axes[0, 1].set_ylim(-1000, 1000)
    axes[0, 1].set_title("Residuals vs Distance (clipped ±$1,000)")
    axes[0, 1].set_xlabel("Distance (miles)")
    axes[0, 1].set_ylabel("Residual: Actual − Predicted ($)")

    # Equipment MAE
    axes[1, 0].bar(eq_rep["equipment"], eq_rep["MAE"], color="#064A56", width=0.55)
    axes[1, 0].set_title("October Holdout MAE by Equipment")
    axes[1, 0].set_ylabel("MAE ($)")
    for i, (m, med) in enumerate(zip(eq_rep["MAE"], eq_rep["Median_AE"])):
        axes[1, 0].text(i, m + 3, f"MAE ${m:.0f}\nMed ${med:.0f}", ha="center", fontsize=8.3)
    axes[1, 0].set_ylim(0, eq_rep["MAE"].max() * 1.25)

    # Distance MAE
    axes[1, 1].bar(dist_rep["distance_group"].astype(str), dist_rep["MAE"], color="#1F7A8C", width=0.6)
    axes[1, 1].set_title("October Holdout MAE by Distance Bucket")
    axes[1, 1].set_ylabel("MAE ($)")
    axes[1, 1].set_xlabel("Distance (miles)")
    for i, m in enumerate(dist_rep["MAE"]):
        axes[1, 1].text(i, m + 4, f"${m:.0f}", ha="center", fontsize=8.5)
    axes[1, 1].set_ylim(0, dist_rep["MAE"].max() * 1.2)

    fig.tight_layout()
    fig.savefig(out_dir / "11_residual_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Feature importance / sensitivity note skipped unless fitted; keep charts grounded in real outputs
    if december_df is not None and not december_df.empty:
        fig, ax = plt.subplots(figsize=(10.8, 4.4), dpi=160)
        d = pd.to_datetime(december_df["date"])
        ax.plot(d, december_df["predicted_rate"], marker="o", linewidth=2.2, color="#064A56")
        ax.set_title("December 2025 Predictions Check (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb)")
        ax.set_ylabel("Predicted Rate ($)")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(out_dir / "12_december_trend_check.png", bbox_inches="tight")
        plt.close(fig)
