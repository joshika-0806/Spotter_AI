"""Exploratory Data Analysis (EDA) script for the Spotter.ai freight-rate dataset.

Produces analytical visualizations in reports/figures/ and a structured JSON summary
in reports/eda_summary.json. No decorative charts are generated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FIGURES_DIR,
    REPORTS_DIR,
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
)

# Consistent professional palette
PALETTE = {
    "primary": "#064A56",
    "secondary": "#1F7A8C",
    "accent": "#D95F02",
    "muted": "#8DA0A6",
    "danger": "#B22222",
    "ok": "#2A9D8F",
    "dry_van": "#064A56",
    "reefer": "#1F7A8C",
    "flatbed": "#D95F02",
}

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
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def compute_base_residuals(df: pd.DataFrame) -> pd.DataFrame:
    """Compute distance/equipment/weight/market_index adjusted RPM residuals."""
    work = df.copy()
    work["rpm"] = work["posted_rate"] / work["distance"]
    norm_mask = (
        (work["rpm"] >= 1.2)
        & (work["rpm"] <= 3.5)
        & work["market_index"].notna()
        & work["weight"].notna()
    )
    sub = work.loc[norm_mask].copy()
    sub["abs_weight"] = sub["weight"].abs()
    sub["inv_dist"] = 1.0 / sub["distance"]
    sub["log_dist"] = np.log(sub["distance"])
    X = pd.get_dummies(
        sub[["inv_dist", "log_dist", "distance", "equipment", "abs_weight", "market_index"]],
        drop_first=True,
    )
    reg = Ridge(alpha=1.0).fit(X, sub["rpm"])
    sub["base_resid"] = sub["rpm"] - reg.predict(X)
    return sub


def plot_target_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    rpm = df["posted_rate"] / df["distance"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=160)

    axes[0].hist(df["posted_rate"], bins=70, color=PALETTE["primary"], alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[0].axvline(df["posted_rate"].median(), color=PALETTE["accent"], linestyle="--", linewidth=1.6, label=f"Median: ${df['posted_rate'].median():,.0f}")
    axes[0].axvline(8000, color=PALETTE["danger"], linestyle=":", linewidth=1.6, label="$8,000 threshold")
    axes[0].set_title("Posted Rate Distribution ($)")
    axes[0].set_xlabel("posted_rate ($)")
    axes[0].set_ylabel("Count")
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].hist(np.log1p(df["posted_rate"]), bins=60, color=PALETTE["secondary"], alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[1].set_title("Log-Transformed Posted Rate")
    axes[1].set_xlabel("log1p(posted_rate)")
    axes[1].set_ylabel("Count")

    axes[2].hist(rpm.clip(upper=6.0), bins=70, color=PALETTE["primary"], alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[2].axvline(1.2, color=PALETTE["danger"], linestyle=":", linewidth=1.4, label=f"Low tail <1.2: {(rpm < 1.2).sum()} ({(rpm < 1.2).mean()*100:.2f}%)")
    axes[2].axvline(3.5, color=PALETTE["accent"], linestyle=":", linewidth=1.4, label=f"High tail >3.5: {(rpm > 3.5).sum()} ({(rpm > 3.5).mean()*100:.2f}%)")
    axes[2].set_title("Rate per Mile ($/mi, clipped at 6)")
    axes[2].set_xlabel("posted_rate / distance ($/mi)")
    axes[2].set_ylabel("Count")
    axes[2].legend(frameon=False, fontsize=8.5)

    fig.suptitle("Target Distribution & Symmetric Extreme-Rate Tails (n = 48,000)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "01_target_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_data_quality(train: pd.DataFrame, val: pd.DataFrame, out_dir: Path) -> None:
    metrics = [
        "Missing weight",
        "Negative weight",
        "Missing market_index",
        "Unseen cities (rate)",
    ]
    train_cities = set(train["pickup"].unique()) | set(train["delivery"].unique())
    train_pcts = [
        train["weight"].isna().mean() * 100,
        (train["weight"] < 0).mean() * 100,
        train["market_index"].isna().mean() * 100,
        0.0,
    ]
    val_unseen = (
        ~val["pickup"].isin(train_cities) | ~val["delivery"].isin(train_cities)
    ).mean() * 100
    val_pcts = [
        val["weight"].isna().mean() * 100,
        (val["weight"] < 0).mean() * 100,
        val["market_index"].isna().mean() * 100,
        val_unseen,
    ]

    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=160)
    b1 = ax.bar(x - width / 2, train_pcts, width, label="Train-Test (Jan–Oct, n=48,000)", color=PALETTE["primary"])
    b2 = ax.bar(x + width / 2, val_pcts, width, label="Validation (Nov–Dec, n=12,000)", color=PALETTE["accent"])
    ax.bar_label(b1, fmt="%.2f%%", padding=3, fontsize=8.5)
    ax.bar_label(b2, fmt="%.2f%%", padding=3, fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Share of Records (%)")
    ax.set_title("Data Quality Issues & Train-to-Validation Shift")
    ax.set_ylim(0, max(val_pcts) * 1.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "02_missing_and_invalid_data.png", bbox_inches="tight")
    plt.close(fig)


def plot_equipment_and_distance(df: pd.DataFrame, out_dir: Path) -> None:
    work = df.copy()
    work["rpm"] = work["posted_rate"] / work["distance"]
    eq_colors = {
        "Dry Van": PALETTE["dry_van"],
        "Reefer": PALETTE["reefer"],
        "Flatbed": PALETTE["flatbed"],
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # Boxplot by equipment (normal range for readability)
    eq_order = ["Dry Van", "Flatbed", "Reefer"]
    data_box = [work.loc[work["equipment"] == e, "rpm"].clip(upper=4.0) for e in eq_order]
    bp = axes[0].boxplot(data_box, tick_labels=eq_order, patch_artist=True, showfliers=False, medianprops={"color": "white", "linewidth": 1.6})
    for patch, eq in zip(bp["boxes"], eq_order):
        patch.set_facecolor(eq_colors[eq])
    axes[0].set_title("Rate per Mile by Equipment")
    axes[0].set_ylabel("Rate per mile ($/mi)")

    # Distance vs posted_rate (sampled)
    sample = work.sample(n=6000, random_state=42)
    for eq in eq_order:
        s = sample[sample["equipment"] == eq]
        axes[1].scatter(s["distance"], s["posted_rate"], s=6, alpha=0.22, color=eq_colors[eq], label=eq)
    axes[1].set_title("Distance vs Posted Rate (sample n=6,000)")
    axes[1].set_xlabel("Distance (miles)")
    axes[1].set_ylabel("Posted rate ($)")
    axes[1].set_ylim(0, 10000)
    axes[1].legend(frameon=False, markerscale=3)

    # Binned median RPM vs distance (nonlinear curve)
    bins = np.array([70, 200, 350, 500, 750, 1000, 1300, 1700, 2200, 2800, 3500])
    work["dist_bin"] = pd.cut(work["distance"], bins=bins)
    for eq in eq_order:
        sub = work[work["equipment"] == eq]
        grp = sub.groupby("dist_bin", observed=False).agg(
            dist_mid=("distance", "median"),
            rpm_med=("rpm", "median"),
        ).dropna()
        axes[2].plot(grp["dist_mid"], grp["rpm_med"], marker="o", linewidth=2.0, color=eq_colors[eq], label=eq)
    axes[2].set_title("Median Rate per Mile vs Distance")
    axes[2].set_xlabel("Distance (miles)")
    axes[2].set_ylabel("Median $/mi")
    axes[2].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_dir / "03_equipment_and_distance.png", bbox_inches="tight")
    plt.close(fig)


def plot_weight_analysis(df: pd.DataFrame, out_dir: Path) -> None:
    work = df[df["weight"].notna()].copy()
    work["rpm"] = work["posted_rate"] / work["distance"]
    work["abs_weight"] = work["weight"].abs()
    work["w_bin"] = pd.cut(
        work["abs_weight"],
        bins=[0, 15000, 22000, 28000, 34000, 40000, 48000],
        labels=["0–15k", "15–22k", "22–28k", "28–34k", "34–40k", "40–48k"],
    )
    pos = work[work["weight"] > 0].groupby("w_bin", observed=False)["rpm"].agg(["median", "count"])
    neg = work[work["weight"] < 0].groupby("w_bin", observed=False)["rpm"].agg(["median", "count"])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=160)
    x = np.arange(len(pos))
    axes[0].plot(x, pos["median"], marker="o", linewidth=2.2, color=PALETTE["primary"], label="Positive weight (n=47,408)")
    axes[0].plot(x, neg["median"], marker="s", linestyle="--", linewidth=2.0, color=PALETTE["accent"], label="Negative weight via |w| (n=292)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pos.index)
    axes[0].set_xlabel("Shipment Weight (lb)")
    axes[0].set_ylabel("Median Rate per Mile ($/mi)")
    axes[0].set_title("Weight vs Median $/mi (Sign-Flip Recovery Check)")
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].hist(work.loc[work["weight"] > 0, "weight"], bins=40, density=True, alpha=0.65, color=PALETTE["primary"], label="Positive weight")
    axes[1].hist(work.loc[work["weight"] < 0, "abs_weight"], bins=25, density=True, alpha=0.55, color=PALETTE["accent"], label="|Negative weight|")
    axes[1].set_xlabel("Weight (lb)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Weight Distribution: Positive vs |Negative|")
    axes[1].legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "04_weight_analysis.png", bbox_inches="tight")
    plt.close(fig)


def plot_quote_signal_regime(train: pd.DataFrame, val: pd.DataFrame, out_dir: Path) -> None:
    rows = []
    for m, g in train.groupby(train["date"].dt.to_period("M")):
        rpm = g["posted_rate"] / g["distance"]
        rows.append(
            {
                "month": m.strftime("%Y-%m"),
                "corr_dist_qs": g["distance"].corr(g["quote_signal"]),
                "corr_rpm_qs": rpm.corr(g["quote_signal"]),
                "exact_2pct": ((rpm - g["quote_signal"]).abs() / rpm < 0.02).mean() * 100,
                "split": "Train-Test",
            }
        )
    for m, g in val.groupby(val["date"].dt.to_period("M")):
        rows.append(
            {
                "month": m.strftime("%Y-%m"),
                "corr_dist_qs": g["distance"].corr(g["quote_signal"]),
                "corr_rpm_qs": np.nan,
                "exact_2pct": np.nan,
                "split": "Validation",
            }
        )
    rdf = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6), dpi=160)
    x = np.arange(len(rdf))
    bar_colors = [
        PALETTE["danger"] if v < -0.3 else (PALETTE["accent"] if v > 0.3 else PALETTE["muted"])
        for v in rdf["corr_dist_qs"]
    ]
    axes[0].bar(x, rdf["corr_dist_qs"], color=bar_colors, edgecolor="white", linewidth=0.5)
    axes[0].axhline(0, color="#333333", linewidth=0.8)
    axes[0].axvline(9.5, color="#333333", linestyle="--", linewidth=1.2)
    axes[0].text(9.6, 0.72, "Val (no target)", fontsize=8.5, color="#333333")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(rdf["month"], rotation=35, ha="right")
    axes[0].set_ylim(-0.9, 0.9)
    axes[0].set_ylabel("Pearson r (distance, quote_signal)")
    axes[0].set_title("quote_signal Regime Shifts: Train vs Validation")

    # Legend patches
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(color=PALETTE["danger"], label="Leaky regime (r ≈ −0.71)"),
        Patch(color=PALETTE["accent"], label="Sign-inverted regime (r ≈ +0.71)"),
        Patch(color=PALETTE["muted"], label="Pure noise regime (r ≈ 0.00)"),
    ]
    axes[0].legend(
        handles=legend_handles,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.0,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
    )

    tr_only = rdf[rdf["split"] == "Train-Test"]
    tx = np.arange(len(tr_only))
    axes[1].bar(tx, tr_only["exact_2pct"], color=[PALETTE["danger"] if e > 50 else PALETTE["muted"] for e in tr_only["exact_2pct"]])
    axes[1].set_xticks(tx)
    axes[1].set_xticklabels(tr_only["month"], rotation=35, ha="right")
    axes[1].set_ylabel("Rows Within 2% of Actual Rate/mi (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Target Leakage Check: |quote_signal − RPM| / RPM < 2%")

    fig.suptitle("Critical Audit Discovery: quote_signal Switches Between Leakage, Inversion, and Noise", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "05_quote_signal_regime_shift.png", bbox_inches="tight")
    plt.close(fig)


def plot_temporal_and_market_index(train: pd.DataFrame, val: pd.DataFrame, resid_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.8), dpi=160, sharex=False)

    tr_mi = train.groupby("date")["market_index"].mean()
    va_mi = val.groupby("date")["market_index"].mean()
    axes[0].plot(tr_mi.index, tr_mi.values, color=PALETTE["primary"], linewidth=1.3, label="Train-Test daily mean market_index")
    axes[0].plot(va_mi.index, va_mi.values, color=PALETTE["accent"], linewidth=1.3, label="Validation daily mean market_index")
    axes[0].axvline(pd.Timestamp("2025-11-01"), color="#333333", linestyle="--", linewidth=1.1)
    axes[0].set_title("Daily Mean market_index Across 2025 (Seasonal + 7-Day Oscillation)")
    axes[0].set_ylabel("market_index")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0].legend(frameon=False)

    daily_r = resid_df.groupby("date")["base_resid"].mean()
    axes[1].plot(daily_r.index, daily_r.values, color=PALETTE["secondary"], linewidth=1.4, label="Daily mean adjusted $/mi residual")
    axes[1].axhline(0, color="#666666", linestyle=":", linewidth=0.9)
    for dt_str, label in [("2025-03-31", "Q1 End"), ("2025-06-30", "Q2 End"), ("2025-09-30", "Q3 End")]:
        axes[1].axvline(pd.Timestamp(dt_str), color=PALETTE["danger"], linestyle="--", alpha=0.65, linewidth=1.1)
        axes[1].text(pd.Timestamp(dt_str), daily_r.max() * 0.92, f" {label}", fontsize=8.5, color=PALETTE["danger"])
    axes[1].set_title("Adjusted $/mi Residual Over Time: Upward Trend + End-of-Quarter Surges")
    axes[1].set_ylabel("Residual ($/mi)")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[1].legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "06_market_index_and_seasonality.png", bbox_inches="tight")
    plt.close(fig)


def plot_eoq_surge(resid_df: pd.DataFrame, out_dir: Path) -> None:
    work = resid_df.copy()
    work["dom"] = work["date"].dt.day
    work["is_eoq"] = work["date"].dt.month.isin([3, 6, 9])

    eoq_curve = work[work["is_eoq"]].groupby("dom")["base_resid"].mean()
    non_eoq_curve = work[~work["is_eoq"]].groupby("dom")["base_resid"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4), dpi=160)
    axes[0].plot(eoq_curve.index, eoq_curve.values, marker="o", linewidth=2.2, color=PALETTE["danger"], label="EOQ months (Mar, Jun, Sep)")
    axes[0].plot(non_eoq_curve.index, non_eoq_curve.values, marker="s", linewidth=2.0, color=PALETTE["primary"], label="Non-EOQ months")
    axes[0].axhline(0, color="#666666", linestyle=":", linewidth=0.9)
    axes[0].set_title("End-of-Quarter Surge by Day of Month")
    axes[0].set_xlabel("Day of Month")
    axes[0].set_ylabel("Mean Adjusted Residual ($/mi)")
    axes[0].legend(frameon=False)

    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_mean = work.groupby(work["date"].dt.dayofweek)["base_resid"].mean()
    axes[1].bar(np.arange(7), dow_mean.values, color=PALETTE["secondary"])
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set_xticks(np.arange(7))
    axes[1].set_xticklabels(dow_labels)
    axes[1].set_title("Day-of-Week Residual Effect (After market_index)")
    axes[1].set_ylabel("Mean Adjusted Residual ($/mi)")

    fig.tight_layout()
    fig.savefig(out_dir / "07_end_of_quarter_surge.png", bbox_inches="tight")
    plt.close(fig)


def plot_geographic_patterns(train: pd.DataFrame, val: pd.DataFrame, resid_df: pd.DataFrame, out_dir: Path) -> None:
    # Remove temporal mean first so city residual reflects pure geography
    work = resid_df.copy()
    work["month"] = work["date"].dt.month
    work["geo_resid"] = work["base_resid"] - work.groupby("month")["base_resid"].transform("mean")

    city_stats = work.groupby("pickup").agg(
        lat=("pickup_lat", "first"),
        lon=("pickup_lon", "first"),
        mean_resid=("geo_resid", "mean"),
        count=("geo_resid", "count"),
    ).reset_index()

    train_cities = set(train["pickup"].unique())
    unseen = val[~val["pickup"].isin(train_cities)].groupby("pickup").agg(
        lat=("pickup_lat", "first"),
        lon=("pickup_lon", "first"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=160)
    sc = ax.scatter(
        city_stats["lon"],
        city_stats["lat"],
        c=city_stats["mean_resid"],
        s=90,
        cmap="RdBu_r",
        vmin=-0.08,
        vmax=0.08,
        edgecolors="#222222",
        linewidth=0.6,
        label="Train cities (64)",
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.88)
    cbar.set_label("Pickup City Mean Residual ($/mi)")

    ax.scatter(
        unseen["lon"],
        unseen["lat"],
        marker="^",
        s=120,
        color="#FFD166",
        edgecolors="#111111",
        linewidth=1.0,
        label="Unseen validation cities (8)",
        zorder=5,
    )
    for _, row in unseen.iterrows():
        ax.annotate(row["pickup"], (row["lon"], row["lat"]), xytext=(5, 4), textcoords="offset points", fontsize=8, fontweight="bold")

    ax.set_title("Geographic Pricing Gradient & 8 Unseen Validation Cities")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "08_geographic_patterns.png", bbox_inches="tight")
    plt.close(fig)


def build_summary(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    rpm = train["posted_rate"] / train["distance"]
    train_cities = set(train["pickup"].unique()) | set(train["delivery"].unique())
    val_cities = set(val["pickup"].unique()) | set(val["delivery"].unique())
    unseen = sorted(val_cities - train_cities)

    monthly_qs = []
    for m, g in train.groupby(train["date"].dt.to_period("M")):
        g_rpm = g["posted_rate"] / g["distance"]
        monthly_qs.append(
            {
                "month": m.strftime("%Y-%m"),
                "n": int(len(g)),
                "corr_rpm_qs": round(float(g_rpm.corr(g["quote_signal"])), 4),
                "corr_dist_qs": round(float(g["distance"].corr(g["quote_signal"])), 4),
                "exact_2pct": round(float(((g_rpm - g["quote_signal"]).abs() / g_rpm < 0.02).mean()), 4),
                "mi_mean": round(float(g["market_index"].mean()), 4),
                "rpm_mean": round(float(g_rpm.mean()), 4),
            }
        )

    return {
        "train_rows": int(len(train)),
        "train_cols": int(train.shape[1]),
        "train_date_min": str(train["date"].min().date()),
        "train_date_max": str(train["date"].max().date()),
        "val_rows": int(len(val)),
        "val_cols": int(val.shape[1]),
        "val_date_min": str(val["date"].min().date()),
        "val_date_max": str(val["date"].max().date()),
        "train_duplicates": int(train.duplicated().sum()),
        "val_duplicates": int(val.duplicated().sum()),
        "train_missing": {k: int(v) for k, v in train.isna().sum().items() if v > 0},
        "val_missing": {k: int(v) for k, v in val.isna().sum().items() if v > 0},
        "train_negative_weights": int((train["weight"] < 0).sum()),
        "val_negative_weights": int((val["weight"] < 0).sum()),
        "train_unique_cities": len(train_cities),
        "val_unique_cities": len(val_cities),
        "unseen_val_cities": unseen,
        "target_stats": {
            "min": round(float(train["posted_rate"].min()), 2),
            "p25": round(float(train["posted_rate"].quantile(0.25)), 2),
            "median": round(float(train["posted_rate"].median()), 2),
            "mean": round(float(train["posted_rate"].mean()), 2),
            "p75": round(float(train["posted_rate"].quantile(0.75)), 2),
            "p99": round(float(train["posted_rate"].quantile(0.99)), 2),
            "max": round(float(train["posted_rate"].max()), 2),
            "count_gt_8000": int((train["posted_rate"] > 8000).sum()),
            "count_rpm_gt_3_5": int((rpm > 3.5).sum()),
            "count_rpm_lt_1_2": int((rpm < 1.2).sum()),
        },
        "equipment_stats": {
            eq: {
                "count": int((train["equipment"] == eq).sum()),
                "mean_rate": round(float(train.loc[train["equipment"] == eq, "posted_rate"].mean()), 2),
                "median_rpm": round(float(rpm[train["equipment"] == eq].median()), 4),
            }
            for eq in sorted(train["equipment"].unique())
        },
        "monthly_quote_signal_audit": monthly_qs,
    }


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(TRAIN_DATA_PATH)
    train["date"] = pd.to_datetime(train["date"], errors="coerce")
    val = pd.read_csv(VALIDATION_DATA_PATH)
    val["date"] = pd.to_datetime(val["date"], errors="coerce")

    resid_df = compute_base_residuals(train)

    plot_target_distribution(train, FIGURES_DIR)
    plot_data_quality(train, val, FIGURES_DIR)
    plot_equipment_and_distance(train, FIGURES_DIR)
    plot_weight_analysis(train, FIGURES_DIR)
    plot_quote_signal_regime(train, val, FIGURES_DIR)
    plot_temporal_and_market_index(train, val, resid_df, FIGURES_DIR)
    plot_eoq_surge(resid_df, FIGURES_DIR)
    plot_geographic_patterns(train, val, resid_df, FIGURES_DIR)

    summary = build_summary(train, val)
    summary_path = REPORTS_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Generated 8 EDA figures in {FIGURES_DIR}")
    print(f"Saved EDA summary to {summary_path}")


if __name__ == "__main__":
    main()
