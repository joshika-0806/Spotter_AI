# Spotter.ai Freight-Rate Prediction ML Pipeline

A reproducible, leak-aware, audited machine learning solution for predicting truckload freight rates (`posted_rate`) for the **Spotter.ai Machine Learning Engineer Technical Assessment**.

---

## Key Highlights & Audit Discoveries

- **Unified Pipeline (`models/best_model.joblib`, 1.46 MB):** One serialized scikit-learn estimator bundle handles training, validation (12,000 loads), and December fixed-lane inference consistently, eliminating the legacy train/inference `weight_invalid` mismatch and separate December model.

- **`quote_signal` Trap Detected & Removed:** Exploratory analysis identified that `quote_signal` switches between target leakage (January, February, March, June, September), sign inversion (April, May, July, October), and noise (August and November–December validation). Dropping it improved August noise-regime validation MAE by **41.3% ($141.38 → $83.05)**.

- **Unseen-City & Forward-Time Validation:** Validation includes 8 unseen cities (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) and projects forward into November–December 2025. Smooth geospatial features and the two-stage **`Hybrid_Huber_HistGBR_LogRPM`** model capture the upward trend and end-of-quarter ramp in forward-time validation without clamping or the legacy ISO `week_of_year` December 29 cliff.

- **Negative-Weight Handling:** Negative weights (0.61% of training rows and 1.21% of validation rows) are handled using absolute values. The `abs(weight)` approach outperformed NaN imputation ($84.12 vs. $96.57 MAE on October negative-weight rows).

---

## Actual Validation Results

Evaluated using **4-fold expanding-window rolling chronological cross-validation** (July, August, September, and October 2025), with no future-data leakage.

| Model | 4-Fold CV Mean MAE | Core MAE (excluding approximately 1.4% spikes) | 4-Fold Mean RMSE | 4-Fold Mean R² | October Holdout MAE | October Holdout R² |
|---|---:|---:|---:|---:|---:|---:|
| **`Hybrid_Huber_HistGBR_LogRPM`** | **$87.36** | **$33.21** | **$624.31** | **0.8285** | **$95.98** | **0.8210** |
| `Hybrid_Huber_HistGBR_RPM` | $87.63 | $33.49 | $624.31 | 0.8285 | $96.47 | 0.8209 |
| `HistGBR_L1_LogRPM` | $95.62 | $41.59 | $625.76 | 0.8277 | $109.89 | 0.8190 |
| `GBR_Huber_LogRPM` | $99.09 | $45.08 | $627.05 | 0.8270 | $118.97 | 0.8175 |
| `Huber_RPM` | $100.76 | $46.79 | $626.20 | 0.8275 | $108.63 | 0.8201 |
| `Ridge_RPM` | $115.83 | $62.11 | $626.72 | 0.8272 | $108.65 | 0.8205 |
| `ExtraTrees_LogRate` | $127.32 | $73.80 | $631.94 | 0.8243 | $136.48 | 0.8155 |
| `RandomForest_LogRate` | $134.18 | $80.63 | $635.32 | 0.8224 | $130.34 | 0.8165 |
| `Dummy_Median` | $1,138.41 | $1,098.14 | $1,550.11 | -0.0568 | $1,146.79 | -0.0522 |

On the 98.35% core non-spike loads in the October holdout, `Hybrid_Huber_HistGBR_LogRPM` achieves:

- **Core MAE:** $35.31
- **Core Median Absolute Error:** $23.88
- **Core MAPE:** 1.51%
- **Core R²:** 0.9986

The core metrics exclude extreme-rate outliers and should not be interpreted as overall prediction performance.

---

## Project Structure

```text
Spotter_AI/
├── data/
│   ├── train-test.csv                        # 48,000 labeled rows (Jan–Oct 2025)
│   ├── validation.csv                        # 12,000 unlabeled rows (Nov–Dec 2025)
│   ├── validation-predictions-template.csv   # Submission template
│   └── december-chart-inputs.csv             # 31 rows with predicted_rate
├── models/
│   ├── best_model.joblib                     # Unified model bundle (1.46 MB)
│   └── model_metadata.json                   # Feature schema, CV metrics, versions
├── src/
│   ├── config.py                             # Central paths, constants, feature definitions
│   ├── features.py                           # Shared FreightFeatureEngineer transformer
│   ├── preprocessing.py                      # ColumnTransformer builders
│   ├── models.py                             # Custom wrappers and model registry
│   ├── evaluation.py                         # Metrics, segmented error reports, plots
│   ├── generate_eda.py                       # EDA figures and JSON summary
│   └── generate_reports.py                   # PDF and DOCX report generation
├── reports/
│   ├── figures/                              # EDA and evaluation figures
│   ├── AUDIT_REPORT.md                       # Pre-fix defect audit and resolutions
│   ├── TECHNICAL_REPORT.md                   # Detailed Markdown technical report
│   ├── Spotter_AI_Technical_Report.pdf       # Technical report
│   ├── Spotter_AI_Technical_Report.docx      # Editable Word report
│   ├── model_comparison.csv                  # Candidate model benchmarks
│   ├── rolling_cv_results.csv                # Chronological CV results
│   ├── quote_signal_ablation.csv             # quote_signal ablation analysis
│   ├── equipment_error_report.csv            # October holdout errors by equipment
│   ├── distance_error_report.csv             # October holdout errors by distance
│   ├── weight_error_report.csv               # October holdout errors by weight
│   ├── temporal_error_report.csv             # October holdout errors by week
│   ├── high_rate_error_report.csv            # High-rate outlier error analysis
│   └── test_predictions_audit.csv             # October holdout audit predictions
├── scorer_results/
│   └── candidate_december.png                # Official December forecast chart
├── train.py                                  # Training entry point
├── predict.py                                # Unified inference entry point
├── score.py                                  # Official assessment scorer
├── validation_predictions.csv                # Final 12,000-row predictions
├── requirements.txt                          # Compatible dependency constraints
├── FINAL_SUBMISSION_CHECKLIST.md             # End-to-end verification checklist
└── .gitignore
```

---

## Reproducibility Instructions

Verified in the local development environment with:

- Python 3.12.4
- scikit-learn 1.7.1
- pandas 2.3.2
- NumPy 2.3.2
- joblib 1.5.1

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Generate EDA reports (optional)

```bash
python src/generate_eda.py
```

### 3. Train and evaluate the model

```bash
python train.py
```

This runs chronological cross-validation, model comparison, ablation analysis, evaluation, and model serialization.

### 4. Generate validation and December predictions

```bash
python predict.py
```

This generates:

- `validation_predictions.csv` — 12,000 validation predictions.
- `data/december-chart-inputs.csv` — 31 December fixed-lane predictions.

### 5. Run the official assessment scorer

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

### 6. Rebuild technical reports (optional)

```bash
python src/generate_reports.py
```

This generates the PDF and editable DOCX technical reports.

---

## Output Files

### Validation predictions

`validation_predictions.csv`

- Exactly 12,000 rows.
- Columns: `load_id`, `predicted_rate`.
- Preserves the validation template ordering (`TE-000001` to `TE-012000`).
- All predictions are finite and positive.

### December fixed-lane predictions

`data/december-chart-inputs.csv`

- Exactly 31 rows covering December 1–31, 2025.
- Fixed lane: Lexington → Fort Wayne.
- Distance: 360 miles.
- Equipment: Dry Van.
- Weight: 32,000 lb.
- Predictions populated by the unified model.
- December 1 prediction: $838.94.
- December 31 prediction: $882.88.

### Official scorer chart

`scorer_results/candidate_december.png`

Generated by the official assessment scoring script.

---

## Limitations & Known Risks

- **Extreme target spikes:** Approximately 1.4% of shipments exhibit random multiplicative target spikes (`<1.2` or `>3.5 $/mi`) that are difficult to explain using the available features. These impose an approximate RMSE floor of $624.

- **High-rate outliers:** October high-rate outliers (≥ $8,000, n=20) have MAE of **$8,737.82**, compared with normal-rate MAE of **$60.22**. The model has substantial difficulty predicting these extreme-rate shipments. This limitation is reflected in the overall RMSE.

- **Missing December market index:** `december-chart-inputs.csv` does not contain `market_index`, so December inference relies on the training-only seasonal and day-of-week baseline.

- **Limited historical data:** Only January–October 2025 labeled data is available. Prior-year Q4 holiday effects, including Thanksgiving and Christmas, are approximated through smooth seasonal and end-of-quarter features.

- **Forward-time generalization:** Validation covers unseen cities and future dates, but performance on future market conditions outside the supplied dataset is not guaranteed.

---

## Final Notes

This project emphasizes chronological validation, leakage investigation, consistent preprocessing, reproducible inference, model auditing, and transparent reporting of model limitations.

The reported metrics are based on the supplied assessment data and evaluation procedure. Final validation performance should be determined using the official assessment evaluation process.