# Spotter AI — Intelligent Freight Rate Prediction

**An end-to-end Machine Learning pipeline for truckload freight rate prediction, featuring leak-aware feature engineering, chronological validation, robust model development, and reproducible inference.**

<p align="center">
  <img src="reports/figures/01_target_distribution.png" alt="Freight rate distribution" width="48%">
  <img src="reports/figures/09_model_comparison.png" alt="Model comparison" width="48%">
</p>

## Project Overview

Spotter AI is a machine learning project developed to predict truckload freight rates (`posted_rate`) using historical shipment information.

The project focuses on building a consistent ML pipeline capable of handling:

- Time-dependent market behaviour and distribution shifts.
- Missing and inconsistent shipment attributes.
- Unseen pickup and delivery locations.
- Unreliable input signals and potential target leakage.
- Extreme freight-rate outliers.
- Consistent preprocessing across training and inference.

The solution uses a unified scikit-learn pipeline with shared feature engineering and a two-stage hybrid regression model.

## Key Highlights

| Area | Implementation |
|---|---|
| Model | Hybrid Huber + Histogram Gradient Boosting |
| Feature engineering | 31 engineered features |
| Validation | 4-fold expanding-window chronological CV |
| Leakage prevention | Excluded unreliable `quote_signal` |
| Weight handling | Absolute-value transformation for negative weights |
| Missing data | Training-only seasonal market-index imputation |
| Generalization | Evaluation across unseen pickup cities |
| Inference | Shared training and prediction pipeline |

## Model Performance

### Overall evaluation

Results from the executed chronological validation experiments:

| Metric | Result |
|---|---:|
| Rolling CV Mean MAE | **$87.36** |
| Rolling CV Mean RMSE | $624.31 |
| Rolling CV Mean R² | 0.8285 |
| October Holdout MAE | **$95.98** |
| October Holdout RMSE | $646.79 |
| October Holdout R² | 0.8210 |

### Core non-spike performance

Extreme-rate outliers have a significant effect on overall prediction error. The following metrics exclude approximately 1.4% extreme target spikes and are presented separately.

| Metric | October Holdout |
|---|---:|
| Core MAE | $35.31 |
| Core Median Absolute Error | $23.88 |
| Core MAPE | 1.51% |
| Core R² | 0.9986 |

**Important:** Core metrics describe performance on the filtered non-spike subset. They are not representative of overall model performance.

## Machine Learning Architecture

```mermaid
flowchart TD
    A[Historical Shipment Data] --> B[Data Quality Audit]
    B --> C[Feature Engineering]
    C --> D[Preprocessing Pipeline]
    D --> E[Model Training]
    E --> F[Chronological Cross-Validation]
    F --> G[Model Comparison and Ablation]
    G --> H[Best Hybrid Model]
    H --> I[Model Serialization]
    I --> J[Prediction Pipeline]
    J --> K[Predicted Freight Rates]
    K --> L[Evaluation and Reporting]
```

### Pipeline components

| Component | Responsibility |
|---|---|
| `src/features.py` | Shared `FreightFeatureEngineer` transformer |
| `src/preprocessing.py` | Preprocessing and transformation builders |
| `src/models.py` | Model wrappers and model registry |
| `src/evaluation.py` | Metrics, segmented evaluation and plots |
| `src/config.py` | Configuration and feature definitions |
| `train.py` | Training and model selection |
| `predict.py` | Unified inference |
| `score.py` | Prediction validation and assessment scoring |

## Feature Engineering

The feature engineering pipeline generates a consistent 31-feature schema.

**1. Geographic features**
- Pickup and delivery coordinates.
- Haversine distance.
- Circuity ratio.
- Coordinate differences and midpoint features.

**2. Distance and weight features**
- Distance transformations.
- Log distance and inverse distance.
- Absolute weight handling.
- Weight-per-mile.
- Missing-weight indicators.

**3. Market and temporal features**
- Market-index imputation.
- Day-of-year and day-of-week cyclical encoding.
- Continuous time trend.
- End-of-quarter indicators and ramp features.

**4. Categorical features**
- Equipment category encoding.
- Unknown-category handling.

Raw city names, `load_id`, raw date and `quote_signal` are excluded from the model's feature inputs.

## Data Quality and Leakage Investigation

An important finding was that `quote_signal` behaved inconsistently across different time periods.

The investigation identified:
- Target leakage during certain months.
- Sign inversion during other months.
- Noise behaviour in August and the November–December validation period.

The feature was removed from the model.

The August noise-regime ablation showed a validation MAE improvement from $141.38 to $83.05, approximately 41.3%.

Negative shipment weights were also investigated. Applying absolute-value transformation performed better than NaN imputation on the October negative-weight subset.

## Validation Strategy

Random K-fold validation was not used as the primary evaluation method because the prediction task involves future dates.

Instead, the project uses **4-fold expanding-window chronological cross-validation**:

| Fold | Training period | Validation period |
|---|---|---|
| 1 | January–June 2025 | July 2025 |
| 2 | January–July 2025 | August 2025 |
| 3 | January–August 2025 | September 2025 |
| 4 | January–September 2025 | October 2025 |

An additional pickup-city GroupKFold evaluation was conducted to investigate generalization to unseen locations.

## Exploratory Data Analysis

The project includes visual analysis of:

- Target-rate distribution.
- Missing and invalid data.
- Equipment and distance patterns.
- Weight distribution.
- `quote_signal` regime changes.
- Market-index seasonality.
- End-of-quarter trends.
- Geographic patterns.
- Model comparison.
- Feature ablation.
- Residual diagnostics.

### Selected visualizations

<p align="center">
  <img src="reports/figures/02_missing_and_invalid_data.png" alt="Data quality analysis" width="48%">
  <img src="reports/figures/03_equipment_and_distance.png" alt="Equipment and distance analysis" width="48%">
  <img src="reports/figures/05_quote_signal_regime_shift.png" alt="Quote signal analysis" width="48%">
  <img src="reports/figures/11_residual_diagnostics.png" alt="Residual diagnostics" width="48%">
</p>

## Technology Stack

- **Programming:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Model Persistence:** Joblib
- **Visualization:** Matplotlib
- **Development Tools:** Git, GitHub

## Repository Structure

```text
Spotter_AI/
│
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
│
├── src/
│   ├── config.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   ├── generate_eda.py
│   └── generate_reports.py
│
├── reports/
│   ├── figures/
│   ├── AUDIT_REPORT.md
│   ├── TECHNICAL_REPORT.md
│   ├── Spotter_AI_Technical_Report.pdf
│   ├── Spotter_AI_Technical_Report.docx
│   ├── model_comparison.csv
│   ├── rolling_cv_results.csv
│   └── quote_signal_ablation.csv
│
├── train.py
├── predict.py
├── score.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Getting Started

### Requirements

- Python 3.12.4
- pip
- Compatible shipment datasets

### 1. Clone the repository

```bash
git clone https://github.com/joshika-0806/Spotter_AI.git
cd Spotter_AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure input datasets

Create a `data/` directory and place the authorized, compatible input datasets there.

The training and prediction scripts expect the dataset paths and column schemas configured in `src/config.py`.

The original assessment datasets are not included in this public repository.

### 5. Train the model

```bash
python train.py
```

### 6. Generate predictions

```bash
python predict.py
```

### 7. Generate exploratory analysis

```bash
python src/generate_eda.py
```

### 8. Generate technical reports

```bash
python src/generate_reports.py
```

For assessment-specific scoring, use the documented arguments supported by `score.py` and the corresponding authorized input files.

## Reports and Documentation

- [Technical Report](reports/TECHNICAL_REPORT.md)
- [Audit Report](reports/AUDIT_REPORT.md)
- [PDF Technical Report](reports/Spotter_AI_Technical_Report.pdf)

## Limitations

- Extreme target-rate spikes significantly increase overall RMSE.
- The model has difficulty predicting unusually high-rate shipments.
- Historical training data covers January–October 2025.
- Market conditions outside the observed dataset may differ.
- Forward-time performance does not guarantee performance under future market changes.

The project reports both overall and filtered core metrics to avoid overstating predictive performance.

## Future Improvements

- Evaluate additional robust regression algorithms.
- Incorporate larger historical freight datasets.
- Investigate more advanced time-series forecasting approaches.
- Improve extreme-rate anomaly detection.
- Monitor prediction drift and retraining requirements.
- Evaluate model performance across additional unseen geographic regions.

## Author

**Joshika S**

AI & ML Engineering | Machine Learning | Python | Data Science

- GitHub: [joshika-0806](https://github.com/joshika-0806)

---

*This project demonstrates practical machine learning engineering through data auditing, leakage prevention, feature engineering, chronological model validation, inference consistency, and transparent evaluation.*
