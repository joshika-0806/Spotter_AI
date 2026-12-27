"""Custom model wrappers and estimator registry for Spotter.ai freight-rate prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.features import FreightFeatureEngineer
from src.preprocessing import build_linear_rpm_preprocessor, build_tabular_preprocessor


class RatePerMileWrapper(BaseEstimator, RegressorMixin):
    """Fit a regressor on rate-per-mile (posted_rate / distance) and rescale by distance.

    When `log_rpm=True`, fits on log(posted_rate / distance) so multiplicative errors
    and heteroscedasticity across short/long hauls are handled naturally.
    """

    def __init__(
        self,
        feature_engineer: FreightFeatureEngineer,
        preprocessor,
        estimator,
        log_rpm: bool = False,
        min_prediction: float = 0.01,
    ) -> None:
        self.feature_engineer = feature_engineer
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.log_rpm = log_rpm
        self.min_prediction = min_prediction

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RatePerMileWrapper":
        dist = pd.to_numeric(X["distance"], errors="coerce").to_numpy(dtype=float)
        y_arr = np.asarray(y, dtype=float)
        rpm = y_arr / dist
        target = np.log(np.clip(rpm, 1e-4, None)) if self.log_rpm else rpm

        self.fe_ = clone(self.feature_engineer)
        X_fe = self.fe_.fit_transform(X)
        self.pre_ = clone(self.preprocessor)
        X_mat = self.pre_.fit_transform(X_fe)
        self.est_ = clone(self.estimator)
        self.est_.fit(X_mat, target)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        dist = pd.to_numeric(X["distance"], errors="coerce").to_numpy(dtype=float)
        X_fe = self.fe_.transform(X)
        X_mat = self.pre_.transform(X_fe)
        pred_target = self.est_.predict(X_mat)
        pred_rpm = np.exp(pred_target) if self.log_rpm else pred_target
        pred_rate = pred_rpm * dist
        return np.maximum(pred_rate, self.min_prediction)


class DirectRateWrapper(BaseEstimator, RegressorMixin):
    """Fit a regressor directly on posted_rate (or log1p(posted_rate)) with shared FE."""

    def __init__(
        self,
        feature_engineer: FreightFeatureEngineer,
        preprocessor,
        estimator,
        log_target: bool = False,
        min_prediction: float = 0.01,
    ) -> None:
        self.feature_engineer = feature_engineer
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.log_target = log_target
        self.min_prediction = min_prediction

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "DirectRateWrapper":
        y_arr = np.asarray(y, dtype=float)
        target = np.log1p(np.clip(y_arr, 0.0, None)) if self.log_target else y_arr

        self.fe_ = clone(self.feature_engineer)
        X_fe = self.fe_.fit_transform(X)
        self.pre_ = clone(self.preprocessor)
        X_mat = self.pre_.fit_transform(X_fe)
        self.est_ = clone(self.estimator)
        self.est_.fit(X_mat, target)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_fe = self.fe_.transform(X)
        X_mat = self.pre_.transform(X_fe)
        pred_target = self.est_.predict(X_mat)
        pred_rate = np.expm1(pred_target) if self.log_target else pred_target
        return np.maximum(pred_rate, self.min_prediction)


class HybridTrendResidualRegressor(BaseEstimator, RegressorMixin):
    """Two-stage hybrid freight-rate model: extrapolating linear RPM + nonlinear residual.

    Stage 1 (HuberRegressor or Ridge) models smooth monotonic trends (`days_since_start`),
    the end-of-quarter ramp (`eoq_ramp`), inverse/log distance, equipment, weight,
    and market_index so out-of-time extrapolation into Nov–Dec 2025 is principled.

    Stage 2 (robust gradient-boosted trees with L1 loss) models residual spatial,
    circuity, calendar, and interaction structure without clamping the global trend.
    """

    def __init__(
        self,
        feature_engineer: FreightFeatureEngineer,
        linear_preprocessor,
        residual_preprocessor,
        linear_estimator,
        residual_estimator,
        log_rpm: bool = False,
        min_prediction: float = 0.01,
    ) -> None:
        self.feature_engineer = feature_engineer
        self.linear_preprocessor = linear_preprocessor
        self.residual_preprocessor = residual_preprocessor
        self.linear_estimator = linear_estimator
        self.residual_estimator = residual_estimator
        self.log_rpm = log_rpm
        self.min_prediction = min_prediction

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "HybridTrendResidualRegressor":
        dist = pd.to_numeric(X["distance"], errors="coerce").to_numpy(dtype=float)
        y_arr = np.asarray(y, dtype=float)
        rpm = y_arr / dist
        target = np.log(np.clip(rpm, 1e-4, None)) if self.log_rpm else rpm

        self.fe_ = clone(self.feature_engineer)
        X_fe = self.fe_.fit_transform(X)

        self.lin_pre_ = clone(self.linear_preprocessor)
        X_lin = self.lin_pre_.fit_transform(X_fe)
        self.lin_est_ = clone(self.linear_estimator)
        self.lin_est_.fit(X_lin, target)
        stage1_pred = self.lin_est_.predict(X_lin)

        residual = target - stage1_pred
        self.res_pre_ = clone(self.residual_preprocessor)
        X_res = self.res_pre_.fit_transform(X_fe)
        self.res_est_ = clone(self.residual_estimator)
        self.res_est_.fit(X_res, residual)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        dist = pd.to_numeric(X["distance"], errors="coerce").to_numpy(dtype=float)
        X_fe = self.fe_.transform(X)
        stage1_pred = self.lin_est_.predict(self.lin_pre_.transform(X_fe))
        stage2_pred = self.res_est_.predict(self.res_pre_.transform(X_fe))
        pred_target = stage1_pred + stage2_pred
        pred_rpm = np.exp(pred_target) if self.log_rpm else pred_target
        pred_rate = pred_rpm * dist
        return np.maximum(pred_rate, self.min_prediction)


def build_candidate_models(
    include_quote_signal: bool = False,
    include_city_names: bool = False,
    handle_negative_weight: str = "abs",
    seasonal_impute_market_index: bool = True,
) -> dict[str, BaseEstimator]:
    """Construct the candidate regression models evaluated on identical CV folds."""
    fe = FreightFeatureEngineer(
        include_quote_signal=include_quote_signal,
        include_city_names=include_city_names,
        handle_negative_weight=handle_negative_weight,
        seasonal_impute_market_index=seasonal_impute_market_index,
    )
    tab_pre = build_tabular_preprocessor(
        scale_numeric=False,
        include_city_names=include_city_names,
        include_quote_signal=include_quote_signal,
        dense_output=True,
    )
    lin_pre = build_linear_rpm_preprocessor()

    return {
        "Dummy_Median": DirectRateWrapper(
            feature_engineer=fe,
            preprocessor=tab_pre,
            estimator=DummyRegressor(strategy="median"),
            log_target=False,
        ),
        "Ridge_RPM": RatePerMileWrapper(
            feature_engineer=fe,
            preprocessor=lin_pre,
            estimator=Ridge(alpha=1.0),
            log_rpm=False,
        ),
        "Huber_RPM": RatePerMileWrapper(
            feature_engineer=fe,
            preprocessor=lin_pre,
            estimator=HuberRegressor(alpha=0.1, epsilon=1.35, max_iter=500),
            log_rpm=False,
        ),
        "RandomForest_LogRate": DirectRateWrapper(
            feature_engineer=fe,
            preprocessor=tab_pre,
            estimator=RandomForestRegressor(
                n_estimators=80,
                max_depth=24,
                min_samples_leaf=5,
                max_features=0.75,
                random_state=RANDOM_STATE,
                n_jobs=2,
            ),
            log_target=True,
        ),
        "ExtraTrees_LogRate": DirectRateWrapper(
            feature_engineer=fe,
            preprocessor=tab_pre,
            estimator=ExtraTreesRegressor(
                n_estimators=80,
                max_depth=24,
                min_samples_leaf=5,
                max_features=0.75,
                random_state=RANDOM_STATE,
                n_jobs=2,
            ),
            log_target=True,
        ),
        "HistGBR_L1_LogRPM": RatePerMileWrapper(
            feature_engineer=fe,
            preprocessor=tab_pre,
            estimator=HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.05,
                max_iter=400,
                max_leaf_nodes=63,
                min_samples_leaf=25,
                l2_regularization=1.0,
                random_state=RANDOM_STATE,
            ),
            log_rpm=True,
        ),
        "GBR_Huber_LogRPM": RatePerMileWrapper(
            feature_engineer=fe,
            preprocessor=tab_pre,
            estimator=GradientBoostingRegressor(
                loss="huber",
                alpha=0.9,
                learning_rate=0.06,
                n_estimators=120,
                max_depth=4,
                min_samples_leaf=25,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
            log_rpm=True,
        ),
        "Hybrid_Huber_HistGBR_RPM": HybridTrendResidualRegressor(
            feature_engineer=fe,
            linear_preprocessor=lin_pre,
            residual_preprocessor=tab_pre,
            linear_estimator=HuberRegressor(alpha=0.1, epsilon=1.35, max_iter=500),
            residual_estimator=HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.04,
                max_iter=450,
                max_leaf_nodes=63,
                min_samples_leaf=25,
                l2_regularization=1.0,
                random_state=RANDOM_STATE,
            ),
            log_rpm=False,
        ),
        "Hybrid_Huber_HistGBR_LogRPM": HybridTrendResidualRegressor(
            feature_engineer=fe,
            linear_preprocessor=lin_pre,
            residual_preprocessor=tab_pre,
            linear_estimator=HuberRegressor(alpha=0.1, epsilon=1.35, max_iter=500),
            residual_estimator=HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.04,
                max_iter=450,
                max_leaf_nodes=63,
                min_samples_leaf=25,
                l2_regularization=1.0,
                random_state=RANDOM_STATE,
            ),
            log_rpm=True,
        ),
    }


def make_clean_pipeline_dict(**kwargs) -> dict[str, BaseEstimator]:
    """Alias returning a fresh dictionary of candidate models."""
    return build_candidate_models(**kwargs)
