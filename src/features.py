"""Shared feature-engineering and data-cleaning transformer for Spotter.ai freight rates.

Used identically during training, cross-validation, holdout evaluation,
validation-set inference (12,000 rows), and December chart inference (31 rows).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    ALL_MODEL_FEATURES,
    DATE_COL,
    REFERENCE_DATE,
)


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in statute miles between coordinate pairs."""
    radius_miles = 3958.7613
    lat1_r = np.radians(np.asarray(lat1, dtype=float))
    lon1_r = np.radians(np.asarray(lon1, dtype=float))
    lat2_r = np.radians(np.asarray(lat2, dtype=float))
    lon2_r = np.radians(np.asarray(lon2, dtype=float))

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * radius_miles * np.arcsin(np.sqrt(a))


class FreightFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free cleaning and feature engineering for freight shipment records.

    Fits only training-derived city coordinate lookups and optional seasonal
    market_index baseline statistics. Never reads target values.

    Parameters
    ----------
    include_quote_signal : bool, default=False
        Whether to retain raw `quote_signal`. Defaults to False because the audit
        proved `quote_signal` switches between target leakage, sign inversion,
        and pure noise across months (and is pure noise in Nov–Dec validation).
    include_city_names : bool, default=False
        Whether to retain raw `pickup` and `delivery` string columns.
    handle_negative_weight : {"abs", "nan"}, default="abs"
        Strategy for negative shipment weights. EDA confirmed negative weights
        are sign-flipped valid weights (identical range and RPM relationship).
    seasonal_impute_market_index : bool, default=False
        If True, fills missing `market_index` using a sine/cosine + day-of-week
        ridge baseline fitted solely on training data. Otherwise leaves NaN for
        downstream `SimpleImputer(strategy="median")`.
    """

    def __init__(
        self,
        include_quote_signal: bool = False,
        include_city_names: bool = False,
        handle_negative_weight: str = "abs",
        seasonal_impute_market_index: bool = False,
    ) -> None:
        self.include_quote_signal = include_quote_signal
        self.include_city_names = include_city_names
        self.handle_negative_weight = handle_negative_weight
        self.seasonal_impute_market_index = seasonal_impute_market_index

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "FreightFeatureEngineer":
        df = X.copy()
        self.pickup_coords_: dict[str, tuple[float, float]] = {}
        self.delivery_coords_: dict[str, tuple[float, float]] = {}
        self.global_coords_: tuple[float, float] = (35.6, -90.9)

        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
            p_grp = df.groupby("pickup")[["pickup_lat", "pickup_lon"]].median()
            self.pickup_coords_ = {
                str(city): (float(row["pickup_lat"]), float(row["pickup_lon"]))
                for city, row in p_grp.iterrows()
                if np.isfinite(row["pickup_lat"]) and np.isfinite(row["pickup_lon"])
            }
            self.global_coords_ = (
                float(df["pickup_lat"].median()),
                float(df["pickup_lon"].median()),
            )

        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            d_grp = df.groupby("delivery")[["delivery_lat", "delivery_lon"]].median()
            self.delivery_coords_ = {
                str(city): (float(row["delivery_lat"]), float(row["delivery_lon"]))
                for city, row in d_grp.iterrows()
                if np.isfinite(row["delivery_lat"]) and np.isfinite(row["delivery_lon"])
            }

        # Combined city dictionary for fallback lookup
        self.city_coords_: dict[str, tuple[float, float]] = {}
        self.city_coords_.update(self.delivery_coords_)
        self.city_coords_.update(self.pickup_coords_)

        # Optional training-only seasonal market_index regression (for missing MI values)
        self.mi_coef_: np.ndarray | None = None
        if self.seasonal_impute_market_index and {"market_index", DATE_COL}.issubset(df.columns):
            mi = pd.to_numeric(df["market_index"], errors="coerce")
            dt = pd.to_datetime(df[DATE_COL], errors="coerce")
            valid = mi.notna() & (mi > 0) & dt.notna()
            if valid.sum() > 30:
                design = self._market_index_design(dt.loc[valid])
                self.mi_coef_, *_ = np.linalg.lstsq(design, mi.loc[valid].to_numpy(dtype=float), rcond=None)

        self.feature_names_out_ = self._build_output_columns()
        return self

    def _build_output_columns(self) -> list[str]:
        cols = list(ALL_MODEL_FEATURES)
        if self.include_city_names:
            cols = ["pickup", "delivery"] + cols
        if self.include_quote_signal:
            cols = cols + ["quote_signal"]
        return cols

    @staticmethod
    def _market_index_design(dt: pd.Series) -> np.ndarray:
        doy = dt.dt.dayofyear.to_numpy(dtype=float)
        dow = dt.dt.dayofweek.to_numpy(dtype=float)
        return np.column_stack(
            [
                np.ones(len(dt)),
                np.sin(2.0 * np.pi * doy / 365.25),
                np.cos(2.0 * np.pi * doy / 365.25),
                np.sin(4.0 * np.pi * doy / 365.25),
                np.cos(4.0 * np.pi * doy / 365.25),
                np.sin(2.0 * np.pi * dow / 7.0),
                np.cos(2.0 * np.pi * dow / 7.0),
            ]
        )

    def _resolve_coordinates(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        def _fill_pair(city_col: str, lat_col: str, lon_col: str, primary_map: dict[str, tuple[float, float]]) -> tuple[pd.Series, pd.Series]:
            if lat_col in df.columns:
                lat = pd.to_numeric(df[lat_col], errors="coerce")
            else:
                lat = pd.Series(np.nan, index=df.index, dtype=float)
            if lon_col in df.columns:
                lon = pd.to_numeric(df[lon_col], errors="coerce")
            else:
                lon = pd.Series(np.nan, index=df.index, dtype=float)

            missing_mask = lat.isna() | lon.isna()
            if missing_mask.any() and city_col in df.columns:
                for idx in df.index[missing_mask]:
                    city = str(df.at[idx, city_col])
                    coords = primary_map.get(city) or self.city_coords_.get(city)
                    if coords is not None:
                        if pd.isna(lat.at[idx]):
                            lat.at[idx] = coords[0]
                        if pd.isna(lon.at[idx]):
                            lon.at[idx] = coords[1]
            return lat.astype(float), lon.astype(float)

        p_lat, p_lon = _fill_pair("pickup", "pickup_lat", "pickup_lon", self.pickup_coords_)
        d_lat, d_lon = _fill_pair("delivery", "delivery_lat", "delivery_lon", self.delivery_coords_)
        return p_lat, p_lon, d_lat, d_lon

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        out = pd.DataFrame(index=df.index)

        # Dates (no ISO week_of_year to eliminate Dec 29–31 wraparound bug)
        dt = pd.to_datetime(df[DATE_COL], errors="coerce")
        ref_ts = pd.Timestamp(REFERENCE_DATE)
        doy = dt.dt.dayofyear.astype(float)
        dow = dt.dt.dayofweek.astype(float)

        q_end = dt.dt.to_period("Q").dt.end_time.dt.normalize()
        days_to_qend = (q_end - dt).dt.days.astype(float)

        # Coordinates (uses provided coordinates or training city lookup)
        p_lat, p_lon, d_lat, d_lon = self._resolve_coordinates(df)
        out["pickup_lat"] = p_lat
        out["pickup_lon"] = p_lon
        out["delivery_lat"] = d_lat
        out["delivery_lon"] = d_lon

        # Distance & geospatial geometry
        distance = pd.to_numeric(df["distance"], errors="coerce")
        distance = distance.where(distance > 0, np.nan).astype(float)
        out["distance"] = distance
        out["log_distance"] = np.log(distance)
        out["inv_distance"] = 1.0 / distance

        hav = pd.Series(haversine_miles(p_lat, p_lon, d_lat, d_lon), index=df.index, dtype=float)
        out["haversine_distance"] = hav
        circuity = distance / hav.clip(lower=1.0)
        out["circuity_ratio"] = circuity.clip(lower=0.5, upper=5.0)
        out["delta_lat"] = d_lat - p_lat
        out["delta_lon"] = d_lon - p_lon
        out["abs_delta_lat"] = (d_lat - p_lat).abs()
        out["abs_delta_lon"] = (d_lon - p_lon).abs()
        out["midpoint_lat"] = 0.5 * (p_lat + d_lat)
        out["midpoint_lon"] = 0.5 * (p_lon + d_lon)

        # Weight cleaning & indicators
        raw_weight = pd.to_numeric(df["weight"], errors="coerce").astype(float)
        out["weight_missing"] = raw_weight.isna().astype(float)
        out["weight_was_negative"] = (raw_weight < 0).astype(float)

        if self.handle_negative_weight == "abs":
            clean_weight = raw_weight.abs()
            clean_weight = clean_weight.where(clean_weight > 0, np.nan)
        elif self.handle_negative_weight == "nan":
            clean_weight = raw_weight.where(raw_weight > 0, np.nan)
        else:
            raise ValueError(f"Unsupported handle_negative_weight: {self.handle_negative_weight}")

        out["weight"] = clean_weight
        out["weight_per_mile"] = clean_weight / distance

        # Market index cleaning & optional training-only seasonal imputation
        if "market_index" in df.columns:
            mi = pd.to_numeric(df["market_index"], errors="coerce").astype(float)
            mi = mi.where(mi > 0, np.nan)
        else:
            mi = pd.Series(np.nan, index=df.index, dtype=float)

        out["market_index_missing"] = mi.isna().astype(float)
        if self.seasonal_impute_market_index and self.mi_coef_ is not None:
            mi_na_mask = mi.isna() & dt.notna()
            if mi_na_mask.any():
                design = self._market_index_design(dt.loc[mi_na_mask])
                mi.loc[mi_na_mask] = np.clip(design @ self.mi_coef_, 0.5, 2.0)
        out["market_index"] = mi

        # Smooth calendar & end-of-quarter features
        out["days_since_start"] = (dt - ref_ts).dt.days.astype(float)
        out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
        out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        out["day_of_month"] = dt.dt.day.astype(float)
        out["is_eoq_month"] = dt.dt.month.isin([3, 6, 9, 12]).astype(float)
        out["days_to_qend"] = days_to_qend
        out["eoq_ramp"] = np.clip(1.0 - days_to_qend / 30.0, 0.0, 1.0)

        # Categorical features
        out["equipment"] = df["equipment"].astype(object)
        if self.include_city_names:
            out["pickup"] = df["pickup"].astype(object)
            out["delivery"] = df["delivery"].astype(object)

        # Optional quote_signal (for ablation experiments ONLY)
        if self.include_quote_signal:
            if "quote_signal" in df.columns:
                out["quote_signal"] = pd.to_numeric(df["quote_signal"], errors="coerce").astype(float)
            else:
                out["quote_signal"] = np.nan

        ordered_cols = self._build_output_columns()
        return out[ordered_cols]
