"""Fitted RFM transforms. Each transform is fitted on the training table and persisted.

Candidates (the transform choice is an experiment, see E3):

* ``cap_standard``    - clip each feature to its 1st-99th percentile, then StandardScaler
                        (the original repository's choice).
* ``log_robust``      - log(1 + x), then RobustScaler (median and IQR).
* ``quantile_normal`` - rank-based QuantileTransformer to a normal distribution.

Feature weights are applied after scaling, so they scale a feature's contribution to
Euclidean distance. Equal weights are the default; alternatives are sensitivity tests.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

TRANSFORM_NAMES = ("cap_standard", "log_robust", "quantile_normal")


@dataclass
class RFMTransform:
    """A fitted, persistable transform from raw RFM columns to clustering space."""

    method: str
    features: tuple[str, ...] = ("recency_days", "frequency", "monetary")
    weights: Mapping[str, float] = field(default_factory=dict)
    lower_quantile: float = 0.01
    upper_quantile: float = 0.99
    random_state: int = 42
    fitted: bool = False

    def __post_init__(self) -> None:
        if self.method not in TRANSFORM_NAMES:
            raise ValueError(f"unknown transform {self.method!r}; expected one of {TRANSFORM_NAMES}")
        self.features = tuple(self.features)
        self.weight_vector_ = np.array([float(self.weights.get(name, 1.0)) for name in self.features])
        if np.any(self.weight_vector_ <= 0):
            raise ValueError("feature weights must be positive")

    def _raw(self, table: pd.DataFrame) -> np.ndarray:
        values = table[list(self.features)].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("RFM table contains non-finite values")
        return values

    def fit(self, table: pd.DataFrame) -> RFMTransform:
        values = self._raw(table)
        if self.method == "cap_standard":
            self.lower_ = np.quantile(values, self.lower_quantile, axis=0)
            self.upper_ = np.quantile(values, self.upper_quantile, axis=0)
            self.scaler_ = StandardScaler().fit(np.clip(values, self.lower_, self.upper_))
        elif self.method == "log_robust":
            self.scaler_ = RobustScaler().fit(np.log1p(np.clip(values, 0, None)))
        else:
            self.quantile_ = QuantileTransformer(
                output_distribution="normal",
                n_quantiles=min(1000, len(values)),
                random_state=self.random_state,
            ).fit(values)
        self.fitted = True
        return self

    def transform(self, table: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("transform must be fitted before use")
        values = self._raw(table)
        if self.method == "cap_standard":
            scaled = self.scaler_.transform(np.clip(values, self.lower_, self.upper_))
        elif self.method == "log_robust":
            scaled = self.scaler_.transform(np.log1p(np.clip(values, 0, None)))
        else:
            scaled = self.quantile_.transform(values)
        return scaled * self.weight_vector_

    def fit_transform(self, table: pd.DataFrame) -> np.ndarray:
        return self.fit(table).transform(table)

    def describe(self) -> dict[str, object]:
        return {
            "method": self.method,
            "features": list(self.features),
            "weights": {name: float(w) for name, w in zip(self.features, self.weight_vector_, strict=True)},
            "lower_quantile": self.lower_quantile,
            "upper_quantile": self.upper_quantile,
        }


def mean_abs_skew(table: pd.DataFrame, features: tuple[str, ...]) -> float:
    """Average absolute sample skewness across the given columns."""
    values = [abs(float(skew(table[name].to_numpy(dtype=float), bias=False))) for name in features]
    return float(np.mean(values))


def skewness_report(table: pd.DataFrame, features: tuple[str, ...], transform_names: tuple[str, ...]) -> pd.DataFrame:
    """Skewness of each feature before and after each transform (for the report)."""
    rows = []
    for name in features:
        row = {"feature": name, "raw_skew": round(float(skew(table[name].to_numpy(dtype=float), bias=False)), 3)}
        for method in transform_names:
            fitted = RFMTransform(method, features=features).fit(table)
            column = fitted.transform(table)[:, features.index(name)] / fitted.weight_vector_[features.index(name)]
            row[f"{method}_skew"] = round(float(skew(column, bias=False)), 3)
        rows.append(row)
    return pd.DataFrame(rows)
