"""Single reproducible inference entry point for validation & December predictions.

Loads the serialized unified model bundle (`models/best_model.joblib`) and generates:
1. `validation_predictions.csv` (12,000 rows: load_id,predicted_rate)
2. Updated `data/december-chart-inputs.csv` (31 rows: original 6 columns + predicted_rate)

Both outputs pass through the EXACT same fitted feature-engineering and preprocessing pipeline.
No separate model is trained on December rows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DECEMBER_INPUT_PATH,
    EXPECTED_DECEMBER_ROWS,
    EXPECTED_VALIDATION_ROWS,
    ID_COL,
    MODEL_BUNDLE_PATH,
    TEMPLATE_PATH,
    VALIDATION_DATA_PATH,
    VALIDATION_PREDICTIONS_PATH,
)


def assert_valid_predictions(values: np.ndarray, expected_len: int, label: str) -> None:
    """Fail loudly if predictions have wrong length, NaN/Inf, or non-positive values."""
    if len(values) != expected_len:
        raise ValueError(f"{label}: expected {expected_len} predictions, got {len(values)}")
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: predictions contain NaN or infinite values")
    if (values <= 0).any():
        raise ValueError(f"{label}: predictions contain non-positive values")


def generate_validation_predictions(model, val_path: Path, template_path: Path, output_path: Path) -> pd.DataFrame:
    val_df = pd.read_csv(val_path)
    template_df = pd.read_csv(template_path)

    if len(val_df) != EXPECTED_VALIDATION_ROWS:
        raise ValueError(f"Expected {EXPECTED_VALIDATION_ROWS} validation rows, got {len(val_df)}")
    if not val_df[ID_COL].astype(str).equals(template_df[ID_COL].astype(str)):
        raise ValueError("load_id ordering mismatch between validation.csv and template!")

    X_val = val_df.drop(columns=[ID_COL], errors="ignore")
    preds = np.asarray(model.predict(X_val), dtype=float)
    assert_valid_predictions(preds, EXPECTED_VALIDATION_ROWS, "validation")

    out_df = pd.DataFrame(
        {
            "load_id": template_df[ID_COL].astype(str),
            "predicted_rate": preds,
        }
    )
    out_df.to_csv(output_path, index=False)
    print(f"Saved {len(out_df):,} validation predictions -> {output_path}")
    print(
        f"  min=${preds.min():,.2f} | median=${np.median(preds):,.2f} | "
        f"mean=${preds.mean():,.2f} | max=${preds.max():,.2f}"
    )
    return out_df


def generate_december_predictions(model, december_path: Path) -> pd.DataFrame:
    dec_df = pd.read_csv(december_path)
    expected_input_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
    if not all(col in dec_df.columns for col in expected_input_cols):
        raise ValueError(f"December CSV missing expected columns: {expected_input_cols}")
    if len(dec_df) != EXPECTED_DECEMBER_ROWS:
        raise ValueError(f"Expected {EXPECTED_DECEMBER_ROWS} December rows, got {len(dec_df)}")

    # Preserve exact original 6 input columns and date order
    input_df = dec_df[expected_input_cols].copy()
    preds = np.asarray(model.predict(input_df), dtype=float)
    assert_valid_predictions(preds, EXPECTED_DECEMBER_ROWS, "december")

    out_df = input_df.copy()
    out_df["predicted_rate"] = preds
    out_df.to_csv(december_path, index=False)

    print(f"\nSaved {len(out_df)} December predictions -> {december_path}")
    print(
        f"  min=${preds.min():,.2f} | mean=${preds.mean():,.2f} | max=${preds.max():,.2f} | "
        f"Dec 1=${preds[0]:,.2f} -> Dec 31=${preds[-1]:,.2f}"
    )
    return out_df


def main() -> None:
    if not MODEL_BUNDLE_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model bundle not found at {MODEL_BUNDLE_PATH}. Run `python train.py` first."
        )

    print(f"Loading model bundle from {MODEL_BUNDLE_PATH}...")
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    model = bundle["model"]
    meta = bundle["metadata"]
    print(f"Model: {meta['best_model_name']} | Features: {len(meta['feature_names_out'])}")

    generate_validation_predictions(model, VALIDATION_DATA_PATH, TEMPLATE_PATH, VALIDATION_PREDICTIONS_PATH)
    generate_december_predictions(model, DECEMBER_INPUT_PATH)
    print("\nInference completed successfully using the single unified pipeline.")


if __name__ == "__main__":
    main()
