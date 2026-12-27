# Spotter.ai Freight-Rate Prediction — Technical Report

**Prepared for:** Spotter.ai Machine Learning Engineering Assessment  
**Selected Production Model:** `Hybrid_Huber_HistGBR_LogRPM` (`models/best_model.joblib`, 1.46 MB)  
**Validation Scheme:** 4-Fold Expanding-Window Rolling Chronological CV (Jul–Oct 2025) + Unseen Pickup-City GroupKFold  

---

## 1. Executive Summary

This report documents the audit, redesign, validation, and productionization of a machine learning system predicting truckload freight `posted_rate` across the continental United States. Starting from an existing prototype containing broken train/inference parity and severe data-leakage hazards, we built a single, reproducible, leak-free scikit-learn pipeline (`src/`, `train.py`, `predict.py`) and verified all deliverables with the unmodified official `score.py`.

**Key Results (Actual Executed Metrics):**
- **4-Fold Rolling CV Mean MAE:** **$87.36** (vs. **$127.32** ExtraTrees, **$134.18** RandomForest, and **$1,138.41** Dummy median baseline)
- **4-Fold Rolling CV Mean Core MAE (excl. ~1.4% random extreme spikes):** **$33.21** (**Core R² = 0.9988**)
- **4-Fold Rolling CV Mean RMSE / R²:** **$624.31** / **0.8285**
- **October 2025 Holdout (completely unseen future month):** **MAE = $95.98**, **Median AE = $24.46**, **Core MAE = $35.31** (**Core MAPE = 1.51%**), **RMSE = $646.79**, **R² = 0.8210** — beating the legacy `best_model.pkl` (**$123.96 MAE**, **$653.62 RMSE**, **0.8172 R²**) by **$27.98 MAE (−22.6%)** while eliminating `quote_signal` leakage.
- **Validation Output:** Exact 12,000 rows in `validation_predictions.csv` (`min=$198.53`, `median=$2,089.12`, `mean=$2,412.65`, `max=$7,092.22`).
- **December 2025 Fixed-Lane Chart:** 31 rows in `data/december-chart-inputs.csv` (`Dec 1 = $838.94` → `Dec 31 = $882.88`), capturing both the weekly market cycle and the end-of-quarter ramp without the legacy ISO-week wraparound cliff.

---

## 2. Business Problem

Accurate spot-market freight-rate prediction enables brokers, carriers, and shippers to price loads competitively, minimize margin leakage, and respond quickly to market tightness. In Spotter.ai's assessment, historical shipments span **January–October 2025** (`48,000` labeled loads), and the model must forecast rates for **November–December 2025** (`12,000` unlabeled loads) plus a fixed-lane December daily curve (`Lexington → Fort Wayne`, 360 miles, Dry Van, 32,000 lb).

Crucially, production freight data exhibits **distribution shift** (unseen lanes/cities, time drift, end-of-quarter surges), **data corruption** (sign-flipped negative weights, missing market indices), **unreliable upstream features** (`quote_signal`), and **heavy-tailed target spikes** (~1.4% random multiplicative outliers).

---

## 3. Dataset Description

| Dataset | Rows | Cols | Date Range | Missing Values | Negative Weights | Duplicates |
|---|---:|---:|---|---|---:|---:|
| `data/train-test.csv` | 48,000 | 14 | 2025-01-01 to 2025-10-31 | `weight`: 300 (0.63%), `market_index`: 374 (0.78%) | 292 (0.61%) | 0 |
| `data/validation.csv` | 12,000 | 13 | 2025-11-01 to 2025-12-31 | `weight`: 165 (1.38%), `market_index`: 249 (2.08%) | 145 (1.21%) | 0 |
| `data/december-chart-inputs.csv` | 31 | 7* | 2025-12-01 to 2025-12-31 | Fixed inputs; no lat/lon, `market_index`, or `quote_signal` | 0 | 0 |

\*`predicted_rate` populated by `predict.py` while preserving the exact 6 original input columns and date order.

**Target (`posted_rate`) Summary (`train-test.csv`):** min `$57.22`, p25 `$1,251.55`, median `$2,030.76`, mean `$2,373.98`, p75 `$3,330.75`, p99 `$5,972.83`, max `$25,533.00`. Zero non-positive values.

---

## 4. Data-Quality Audit & Critical Discovery

1. **`quote_signal` Regime-Switching Trap:** Across the 12 months of 2025, `quote_signal` flips sharply between three incompatible behaviors:
   - **Leaky (Jan, Feb, Mar, Jun, Sep 2025):** `92.4%–94.3%` of rows fall within 2% of actual `posted_rate / distance`; `r(distance, quote_signal) ≈ −0.71`.
   - **Sign-Inverted (Apr, May, Jul, Oct 2025):** Reflected around ~2.075 (`RPM + quote_signal ≈ 4.15`); `r(distance, quote_signal) ≈ +0.71`, `r(RPM, quote_signal) ≈ −0.46`.
   - **Pure Noise (Aug 2025, Nov 2025 val, Dec 2025 val):** Gaussian noise `N(2.05, 0.22)` with `r(distance, quote_signal) ≈ 0.00` (`Aug: +0.015`, `Nov: +0.017`, `Dec: +0.005`).
   - **Decision:** Exclude `quote_signal` entirely from modeling. See Section 9 for the empirical ablation proving a **41.3% MAE reduction on August**.
2. **Sign-Flipped Negative Weights:** Negative weights share the exact opposite magnitude range (`−47,500` to `0` lb) and produce the same median `$/mi` relationship when transformed with `abs(weight)`.
3. **8 Unseen Validation Cities:** `validation.csv` contains 72 unique cities vs. 64 in training. Unseen cities are `Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, and `San Diego`, expanding minimum latitude from `28.36°` to `25.50°`.
4. **Symmetric Extreme-Rate Outliers (~1.41%):** `342` rows (`0.71%`) have `RPM > 3.5` (typically `2.4×–5.4×` normal rates) and `335` rows (`0.70%`) have `RPM < 1.2`, distributed uniformly across months, equipment, distances, and weights.
5. **Missing Data Rate Doubles in Validation:** Missing `weight`, negative `weight`, and missing `market_index` roughly double between Jan–Oct and Nov–Dec, making robust imputation mandatory.

---

## 5. Exploratory Data Analysis Insights

Key EDA charts are saved in `reports/figures/`:
- `01_target_distribution.png`: Right-skewed `posted_rate` and symmetric extreme-rate tails around `$/mi` ∈ `[1.2, 3.5]`.
- `02_missing_and_invalid_data.png`: Train vs. validation missingness, negative-weight, and unseen-city shifts.
- `03_equipment_and_distance.png`: Strong nonlinear short-haul premium (`0–200 mi: $2.79/mi` vs. `2,000–4,000 mi: $1.93/mi`) and clear equipment hierarchy (`Dry Van`: median `$2.0462/mi`, `Flatbed`: `$2.2197/mi`, `Reefer`: `$2.3115/mi`).
- `04_weight_analysis.png`: Positive and `|negative|` weight distributions match identically across RPM bins.
- `05_quote_signal_regime_shift.png`: Visual proof of the three `quote_signal` regimes.
- `06_market_index_and_seasonality.png`: `market_index` combines an annual seasonal cycle with a crisp 7-day oscillation; adjusted `$/mi` residuals reveal a steady upward linear trend (`+0.000425 $/mi/day`, ≈`+$0.013/mi/month`) plus sharp Q1/Q2/Q3 end-of-quarter surges (`+$0.11–$0.12/mi`).
- `07_end_of_quarter_surge.png`: Day-of-month comparison showing EOQ months (`Mar, Jun, Sep`) ramping steeply across the final 30 days.
- `08_geographic_patterns.png`: Smooth spatial gradient (Texas/South-Central highest `+$0.07/mi`, Northeast/Great Lakes lowest `−$0.07/mi`) covering all 8 unseen validation cities.

---

## 6. Feature Engineering

A single scikit-learn transformer (`FreightFeatureEngineer` in `src/features.py`) produces the identical 31-column schema (`30` numeric + `equipment`) for training, validation, and December inference:
- **Coordinates & Geometry (12):** `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `haversine_distance`, `circuity_ratio` (clipped `[0.5, 5.0]`), `delta_lat`, `delta_lon`, `abs_delta_lat`, `abs_delta_lon`, `midpoint_lat`, `midpoint_lon`. For December inputs lacking coordinates, exact training-set city coordinates are looked up inside the fitted transformer.
- **Distance Transforms (3):** `distance`, `log_distance`, `inv_distance` (capturing fixed-cost + per-mile pricing curvature).
- **Weight Cleaning (4):** `weight` (via `abs(weight)` for negative sign flips, `NaN` for `0`), `weight_missing`, `weight_was_negative`, `weight_per_mile`.
- **Market Index (2):** `market_index` (imputed when missing via a training-only seasonal + day-of-week least-squares baseline), `market_index_missing`.
- **Smooth Calendar & EOQ Features (9):** `days_since_start` (continuous extrapolation axis), `doy_sin`, `doy_cos`, `dow_sin`, `dow_cos`, `day_of_month`, `is_eoq_month`, `days_to_qend`, `eoq_ramp = clip(1 − days_to_qend / 30, 0, 1)`. **ISO `week_of_year` was intentionally removed** to eliminate the Dec 29–31 wraparound bug.
- **Categorical (1):** `equipment` (`OneHotEncoder(handle_unknown="ignore")`).
- **Excluded:** `quote_signal` (regime-switching trap), `load_id`, raw `date`, and raw city names (verified via GroupKFold ablation).

---

## 7. Validation Methodology

Because validation lies strictly in the future (`2025-11-01` to `2025-12-31`), random K-fold splits would leak temporal information and mix incompatible `quote_signal` regimes. We therefore used **4-fold expanding-window rolling chronological CV**:
- **Fold 1 (`2025-07`):** Train Jan–Jun (`28,806` rows) → Val Jul (`4,912` rows, inverted `quote_signal`)
- **Fold 2 (`2025-08`):** Train Jan–Jul (`33,718` rows) → Val Aug (`4,759` rows, **pure-noise `quote_signal`**, closest match to Nov–Dec)
- **Fold 3 (`2025-09`):** Train Jan–Aug (`38,477` rows) → Val Sep (`4,670` rows, **EOQ month**, tests `eoq_ramp` generalization like December)
- **Fold 4 (`2025-10`):** Train Jan–Sep (`43,147` rows) → Val Oct (`4,853` rows, primary holdout matching the original `2025-10-01` cutoff)

In addition, we ran a **4-fold `GroupKFold` on `pickup` city** to test generalization to completely unseen cities.

---

## 8. Model Comparison & Ablations

### 8.1 Algorithm Comparison (Sorted by 4-Fold Rolling CV Mean MAE)

| Model | CV Mean MAE ($) | CV Mean Core MAE ($) | CV Mean RMSE ($) | CV Mean R² | Oct MAE ($) | Oct Core MAE ($) | Oct RMSE ($) | Oct R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Hybrid_Huber_HistGBR_LogRPM`** | **$87.36** | **$33.21** | **$624.31** | **0.8285** | **$95.98** | **$35.31** | **$646.79** | **0.8210** |
| `Hybrid_Huber_HistGBR_RPM` | $87.63 | $33.49 | $624.31 | 0.8285 | $96.47 | $35.80 | $646.90 | 0.8209 |
| `HistGBR_L1_LogRPM` | $95.62 | $41.59 | $625.76 | 0.8277 | $109.89 | $49.49 | $650.37 | 0.8190 |
| `GBR_Huber_LogRPM` | $99.09 | $45.08 | $627.05 | 0.8270 | $118.97 | $58.62 | $652.91 | 0.8175 |
| `Huber_RPM` | $100.76 | $46.79 | $626.20 | 0.8275 | $108.63 | $48.19 | $648.34 | 0.8201 |
| `Ridge_RPM` | $115.83 | $62.11 | $626.72 | 0.8272 | $108.65 | $48.25 | $647.52 | 0.8205 |
| `ExtraTrees_LogRate` | $127.32 | $73.80 | $631.94 | 0.8243 | $136.48 | $76.60 | $656.52 | 0.8155 |
| `RandomForest_LogRate` | $134.18 | $80.63 | $635.32 | 0.8224 | $130.34 | $70.26 | $654.81 | 0.8165 |
| `Dummy_Median` | $1,138.41 | $1,098.14 | $1,550.11 | -0.0568 | $1,146.79 | $1,101.75 | $1,567.97 | -0.0522 |

### 8.2 Ablation Studies

**`quote_signal` Ablation (`HistGBR_L1_LogRPM`):**
- Jul (Inverted): WITH `$101.67` → WITHOUT **`$98.44`** (−$3.23)
- **Aug (Pure Noise — matches Nov–Dec!):** WITH `$141.38` → WITHOUT **`$83.05`** (**−$58.33 / −41.3%**)
- Sep (Leaky): WITH `$94.43` → WITHOUT **`$92.26`** (−$2.17)
- Oct (Inverted): WITH `$128.34` → WITHOUT **`$110.51`** (**−$17.83 / −13.9%**)

**Negative Weight Handling (Oct Holdout):** `abs(weight)` achieved **$84.12 MAE** on the 33 negative-weight rows vs. **$96.57 MAE** for `NaN` imputation.

**Unseen City Generalization (4-Fold GroupKFold on `pickup`):** Coordinate-only features achieved **$86.47 MAE** (Core **$36.33**) vs. **$86.43 MAE** (Core **$36.29**) with high-cardinality city OHE — validating our simpler, unseen-city-safe spatial representation.

---

## 9. Error Analysis (October 2025 Unseen Holdout)

- **By Equipment:** `Dry Van` (`n=2,745`): MAE `$92.90`, Median AE `$24.84`, MAPE `4.27%`; `Flatbed` (`n=918`): MAE `$89.28`, Median AE `$23.14`, MAPE `4.25%`; `Reefer` (`n=1,190`): MAE `$108.28`, Median AE `$24.93`, MAPE `5.16%`.
- **By Distance:** `0–500 mi`: MAE `$39.44` (Median `$9.60`); `500–1,000 mi`: MAE `$63.46` (Median `$21.62`); `1,000–2,000 mi`: MAE `$123.23` (Median `$38.64`); `2,000–4,000 mi`: MAE `$187.01` (Median `$58.98`). Percentage error remains stable across distances (`4.25%–5.01%`).
- **By Weight:** `0–20k lb`: MAE `$117.92` (Median `$20.86`); `20k–30k`: `$86.47` (`$23.91`); `30k–40k`: `$100.38` (`$25.56`); `40k+`: `$95.60` (`$23.96`).
- **High-Rate Outliers (`≥ $8,000`, `n=20`):** MAE `$8,737.82`. These unpredictable multiplicative spikes explain why RMSE (`$646.79`) and all-row mean bias (`+$52`) exceed the core regime (`Core MAPE = 1.51%`, `Core Median AE = $23.88`, `Core Mean Bias = +$18.61`).

---

## 10. Final Model Selection & December Prediction Methodology

`Hybrid_Huber_HistGBR_LogRPM` was selected because it ranked **#1 across both 4-fold rolling CV Mean MAE ($87.36) and October holdout MAE ($95.98)**, achieved the **lowest RMSE ($624.31 CV / $646.79 Oct)**, and generalizes linearly in time (`days_since_start`) and smoothly across geography (`lat/lon`) while resisting random target spikes via Huber + L1 losses.

For **December 2025 (`data/december-chart-inputs.csv`)**, the exact same serialized pipeline (`models/best_model.joblib`) was invoked via `predict.py` with **no separate model**:
- `Lexington` and `Fort Wayne` coordinates are filled from training-set city lookups stored in `FreightFeatureEngineer`.
- Missing `market_index` is filled from the training-only seasonal + day-of-week baseline.
- `eoq_ramp` smoothly captures the Q4 end-of-quarter ramp, lifting predicted rates cleanly from **`$838.94` (Dec 1) to `$882.88` (Dec 31)** with natural weekly oscillation and zero wraparound cliffs.
- `scorer_results/candidate_december.png` was generated by the unmodified official `score.py`.

---

## 11. Architecture & Reproducibility

```text
Raw CSV (train / val / december)
   └─► FreightFeatureEngineer (src/features.py)
         • Training-fitted city coord lookup & seasonal market_index baseline
         • Drop quote_signal; abs(weight) + flags; geospatial & circuity features
         • Continuous days_since_start, cyclic sin/cos, smooth eoq_ramp
   └─► HybridTrendResidualRegressor (models/best_model.joblib, 1.46 MB)
         • Stage 1: StandardScaler + OHE(equipment) → HuberRegressor on log(RPM)
         • Stage 2: MedianImputer + OHE(equipment) → HistGBR(L1) on Stage-1 residual
         • Output: max(0.01, exp(stage1 + stage2) * distance)
```

Execute end-to-end with:
```bash
pip install -r requirements.txt
python src/generate_eda.py
python train.py
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
python src/generate_reports.py
```

---

## 12. Limitations & Future Improvements

1. **Unpredictable Multiplicative Outliers:** The ~1.4% extreme spikes cannot be predicted from the supplied features and impose a hard floor on RMSE (`~$624`) and R² (`~0.83`). In production, spot-quote anomaly detection, probabilistic quantile prediction intervals (`P10/P50/P90`), or shipper/broker urgency signals would improve risk management.
2. **December `market_index` Missingness:** Because `december-chart-inputs.csv` omits `market_index`, predictions rely on the training-only seasonal + weekly baseline. In production, real-time lane-level index feeds should be supplied at inference time.
3. **Mild Positive Core Bias (`+$18.61` in Oct):** October exhibited a small upward step around Oct 5 (`+$0.04/mi`) relative to linear extrapolation; online retraining or rolling drift monitoring would adapt faster to step-regime changes.
4. **Cross-Year Holiday Effects:** With only 10 months of training history (no prior November/December labels), Thanksgiving and Christmas capacity effects cannot be learned directly from data and are approximated via `eoq_ramp` and `doy_sin/cos`.
