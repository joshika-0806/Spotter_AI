# Project Audit Report — Spotter.ai Freight-Rate ML Assessment

**Audit Date:** December 2026  
**Scope:** Complete code, data, preprocessing, feature-engineering, model, prediction, dependency, and scoring review of `d:\Spotter_AI` prior to modification.

---

## 1. Executive Audit Summary

The original project contained a working exploratory foundation and passed basic format validation with `score.py`, but suffered from **five critical ML/engineering defects** and **five medium-severity quality gaps** that would cause runtime crashes on re-execution, severe generalization error on `validation.csv` (Nov–Dec 2025), and an inverted/erroneous December 2025 trend chart.

All defects were reproduced, diagnosed from first principles, fixed in a single unified scikit-learn pipeline (`src/` + `train.py` + `predict.py`), validated with expanding-window rolling chronological CV and targeted ablations, and re-scored cleanly with the unmodified official `score.py`.

---

## 2. Critical Defects Identified & Fixed

| # | Severity | Component | Defect Found | Root Cause & Impact | Resolution |
|---|---|---|---|---|---|
| 1 | **CRITICAL** | `legacy/model_training.py`, `legacy/generate_predictions.py`, `legacy/model_analysis.py` | **Train/inference feature schema mismatch (`weight_invalid` missing)** | `best_model.pkl` (saved 09:45) expects 18 features including `weight_invalid`. Neither `generate_predictions.py` (08:58) nor `model_analysis.py` (09:12) creates `weight_invalid` or cleans negative weights. Existing `validation_predictions.csv` was **stale** (generated from an earlier model before `weight_invalid` was added); re-running `generate_predictions.py` crashes. | Replaced duplicate feature functions with one serialized `FreightFeatureEngineer` transformer (`src/features.py`) embedded directly inside the saved model bundle (`models/best_model.joblib`). |
| 2 | **CRITICAL** | `data/train-test.csv`, `data/validation.csv` | **`quote_signal` regime-switching trap (leakage, inversion, and noise)** | Monthly audit proved `quote_signal` is: (a) **within 2% of actual `posted_rate/distance`** for 92.4–94.3% of rows in Jan, Feb, Mar, Jun, Sep (`r(dist, qs) ≈ −0.71`); (b) **sign-inverted** (`rpm + qs ≈ 4.15`) in Apr, May, Jul, Oct (`r(dist, qs) ≈ +0.71`); and (c) **pure uncorrelated noise** `N(2.05, 0.22)` in Aug (`r = +0.015`), **Nov validation (`r = +0.017`)**, and **Dec validation (`r = +0.005`)**. All legacy models kept `quote_signal`, corrupting trees and inflating/invalidating CV metrics. | Dropped `quote_signal` from the production pipeline. Verified via 4-fold ablation (`reports/quote_signal_ablation.csv`): dropping it cut MAE from **$141.38 → $83.05 (−41.3%)** on pure-noise Aug and **$128.34 → $110.51 (−13.9%)** on inverted Oct. |
| 3 | **CRITICAL** | `legacy/december_model.py`, `data/december-chart-inputs.csv` | **Separate unaligned December model & ISO `week_of_year` cliff** | `december_model.py` trained a separate 30-tree ExtraTrees model on only 11 features (no coordinates, no `market_index`, no log target, no weight cleaning) and mutated `data/december-chart-inputs.csv` in place. Worse, `date.dt.isocalendar().week` wraps from week 52 to **week 1 on 2025-12-29**, producing a spurious **$50 drop ($874 → $825)** at year-end instead of the true end-of-quarter surge. | Eliminated `december_model.py`. Both validation (12,000 rows) and December (31 rows) now pass through the **same** `models/best_model.joblib` via `predict.py`. Removed ISO `week_of_year` and added cyclical `doy_sin/cos`, `dow_sin/cos`, and smooth `eoq_ramp`. Dec predictions now climb smoothly from **$838.94 (Dec 1) → $882.88 (Dec 31)**. |
| 4 | **CRITICAL** | `legacy/model_training.py`, `legacy/validation_experiment.py` | **Tree-based extrapolation failure & unmodeled temporal structure** | Training data spans Jan–Oct 2025 while validation spans Nov–Dec 2025. EDA revealed a steady upward trend (`+0.000425 $/mi/day`, ≈`+$0.013/mi/month`) **plus** an end-of-quarter ramp (`+$0.11–$0.12/mi` across the last 30 days of Mar, Jun, Sep). Pure tree models clamp `month=11, 12` to `month=10` and miss the upward drift. Also, `validation_experiment.py` validated on **September** where `quote_signal` was 93.5% target-leaky. | Built `HybridTrendResidualRegressor`: Stage 1 `HuberRegressor` extrapolates smooth linear trend (`days_since_start`), `eoq_ramp`, `inv_distance`, `log_distance`, equipment, weight, `market_index`, and lat/lon; Stage 2 `HistGradientBoostingRegressor(loss="absolute_error")` fits nonlinear residuals. Evaluated on 4-fold expanding chronological CV (Jul, Aug, Sep, Oct). |
| 5 | **CRITICAL** | `data/train-test.csv`, `data/validation.csv` | **Negative weight handling discarded valid signal** | 292 train rows (`0.61%`) and 145 validation rows (`1.21%`) contain negative weights spanning the exact opposite range (`−47,500` to `0` lb vs `0` to `+47,500` lb). Legacy training converted them to `NaN` (median impute), while legacy `generate_predictions.py` and `december_model.py` left them negative. | EDA confirmed negative weights have the same median RPM vs `|weight|` as positive weights. Switched to `abs(weight)` with explicit `weight_was_negative` and `weight_missing` flags. Oct ablation on negative-weight rows confirmed `abs` (**$84.12 MAE**) beats `nan` (**$96.57 MAE**). |

---

## 3. Medium-Severity Findings & Improvements

| # | Area | Finding | Fix Applied |
|---|---|---|---|
| 6 | **Unseen Cities** | `validation.csv` introduces **8 unseen cities** (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) and latitudes down to `25.50°` (vs `28.36°` train min). High-cardinality city OHE cannot generalize to them. | Replaced raw city OHE with smooth geospatial features (`pickup_lat/lon`, `delivery_lat/lon`, `haversine_distance`, `circuity_ratio`, `delta_lat/lon`, `abs_delta_lat/lon`, `midpoint_lat/lon`). GroupKFold-by-pickup verified equal/cleaner generalization (**$86.47** vs **$86.43** MAE) with zero unseen-category sparsity. |
| 7 | **Extreme Outliers** | Target exhibits symmetric multiplicative outlier spikes (~0.71% high with `RPM > 3.5`, ~0.70% low with `RPM < 1.2`) roughly uniform across months, equipment, and distances. Unhandled L2 loss chases random spikes (`$8,000–$25,533`). | Combined `log(rate / distance)` target modeling with Huber (Stage 1) and L1 `absolute_error` (Stage 2) losses. Oct MAE dropped from **$123.96** (legacy ExtraTrees) to **$95.98** (**−22.6%**), Median AE ≈ **$24.46**. |
| 8 | **Missing `market_index`** | 374 train rows (`0.78%`), 249 val rows (`2.08%`), and all 31 December chart rows lack `market_index`. `market_index` has a strong annual seasonal curve + 7-day cycle. | Added a training-only seasonal + day-of-week least-squares baseline inside `FreightFeatureEngineer` (`seasonal_impute_market_index=True`) with `market_index_missing` flag, avoiding leakage from validation dates and preventing flat median distortion in December. |
| 9 | **Dependencies** | `requirements.txt` listed only `matplotlib`, `numpy`, `pandas` — omitting `scikit-learn` and `joblib`. | Updated `requirements.txt` with compatible constraints for `numpy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib`, `reportlab`, `python-docx`, and `Pillow`. |
| 10 | **Repository Hygiene & Model Size** | Root directory mixed 9 overlapping scripts, 6 stale CSVs, and two huge `.pkl` models (`45.96 MB` + `26.29 MB` = `72.25 MB`). Also `legacy/eda.py` used interactive `plt.show()` without saving charts. | Archived legacy scripts/artifacts under `legacy/`, created clean `src/` modules + single `train.py` and `predict.py` entry points, saved compressed `models/best_model.joblib` (**1.46 MB**, 31× smaller than legacy `best_model.pkl`), added `.gitignore`, and generated 11 saved figures in `reports/figures/`. |

---

## 4. Items Verified Clean (No Issues)

- **Duplicates:** Zero exact duplicate rows and zero duplicate `load_id` values in both `data/train-test.csv` (48,000 rows) and `data/validation.csv` (12,000 rows).
- **Dates & Distances:** Zero invalid dates and zero non-positive distances in both datasets.
- **Equipment Values:** Exact same three categories (`Dry Van`, `Flatbed`, `Reefer`) in train and validation; zero unseen equipment types.
- **ID Ordering:** `validation.csv` and `validation-predictions-template.csv` share identical 12,000 `load_id` order (`TE-000001` through `TE-012000`).
- **Official Scorer:** `score.py` was left completely untouched and passes on all checks.
- **Original Data Note:** `data/train-test.csv`, `data/validation.csv`, and `data/validation-predictions-template.csv` were never modified. `data/december-chart-inputs.csv` had already been overwritten in place by the pre-audit `legacy/december_model.py`; our `predict.py` preserved the exact 6 input columns and 31 dates while updating only `predicted_rate`.

---

## 5. Legacy vs. Final Audited Pipeline Summary

| Metric (October 2025 Unseen Holdout) | Legacy `Extra Trees Log Target` (with `quote_signal`) | Audited `Hybrid_Huber_HistGBR_LogRPM` (clean, no `quote_signal`) | Change |
|---|---:|---:|---:|
| MAE ($) | $123.96 | **$95.98** | **−$27.98 (−22.6%)** |
| RMSE ($) | $653.62 | **$646.79** | **−$6.83 (−1.0%)** |
| R² | 0.8172 | **0.8210** | **+0.0038** |
| Model Artifact Size | 45.96 MB (+26.29 MB Dec) | **1.46 MB (single model)** | **−98.0% total** |
| Shared Train/Val/Dec Pipeline | No (3 diverging paths) | **Yes (1 serialized bundle)** | Fixed |
| Official `score.py` | Passed on stale output | **Passed on freshly generated output** | Verified |
