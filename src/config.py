"""Central configuration and constants for the Spotter.ai freight-rate ML pipeline."""

from __future__ import annotations

from pathlib import Path

# Project paths (relative to repository root; never hardcoded to a specific machine)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SCORER_DIR = PROJECT_ROOT / "scorer_results"

# Input datasets
TRAIN_DATA_PATH = DATA_DIR / "train-test.csv"
VALIDATION_DATA_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation-predictions-template.csv"
DECEMBER_INPUT_PATH = DATA_DIR / "december-chart-inputs.csv"

# Outputs
MODEL_BUNDLE_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
VALIDATION_PREDICTIONS_PATH = PROJECT_ROOT / "validation_predictions.csv"
DECEMBER_CHART_PATH = SCORER_DIR / "candidate_december.png"

# Reproducibility and domain constants
RANDOM_STATE = 42
TARGET_COL = "posted_rate"
ID_COL = "load_id"
DATE_COL = "date"
HIGH_RATE_THRESHOLD = 8000.0
EXTREME_RPM_HIGH = 3.5
EXTREME_RPM_LOW = 1.2
REFERENCE_DATE = "2025-01-01"
HOLDOUT_CUTOFF_DATE = "2025-10-01"
EXPECTED_VALIDATION_ROWS = 12_000
EXPECTED_DECEMBER_ROWS = 31

# Raw feature groups (note: quote_signal is intentionally EXCLUDED after regime audit)
RAW_CATEGORICAL_FEATURES = ["pickup", "delivery", "equipment"]
RAW_COORDINATE_FEATURES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
RAW_NUMERIC_FEATURES = ["distance", "weight", "market_index"]

# Unified model feature schema (identical across train, validation, and December inference)
NUMERIC_MODEL_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "log_distance",
    "inv_distance",
    "haversine_distance",
    "circuity_ratio",
    "delta_lat",
    "delta_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "midpoint_lat",
    "midpoint_lon",
    "weight",
    "weight_missing",
    "weight_was_negative",
    "weight_per_mile",
    "market_index",
    "market_index_missing",
    "days_since_start",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
    "day_of_month",
    "is_eoq_month",
    "eoq_ramp",
    "days_to_qend",
]

CATEGORICAL_MODEL_FEATURES = [
    "equipment",
]

# Optional high-cardinality city features tested in ablation (excluded from primary smooth spatial model
# unless validated to improve generalization on unseen cities)
CITY_FEATURES = ["pickup", "delivery"]

# Linear / smooth trend features used by the linear stage of the hybrid model
LINEAR_NUMERIC_FEATURES = [
    "inv_distance",
    "log_distance",
    "distance",
    "weight",
    "market_index",
    "days_since_start",
    "eoq_ramp",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]

ALL_MODEL_FEATURES = NUMERIC_MODEL_FEATURES + CATEGORICAL_MODEL_FEATURES
