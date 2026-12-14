"""Feature engineering and preprocessing, packaged as one scikit-learn pipeline step.

Keeping every transformation inside the pipeline means training and serving run
exactly the same code, and nothing is learned from validation or test data
(no data leakage).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC

ADD_ON_SERVICES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
ENGINEERED = ["num_addon_services", "avg_monthly_spend", "charge_increase", "is_new_customer"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add business features that the raw columns only imply."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # More add-ons = more reasons to stay ("stickiness").
        X["num_addon_services"] = (X[ADD_ON_SERVICES] == "Yes").sum(axis=1)
        # Average bill over the customer's whole life.
        X["avg_monthly_spend"] = X["TotalCharges"] / np.maximum(X["tenure"], 1)
        # Positive when today's bill is above their historical average: a price rise.
        X["charge_increase"] = X["MonthlyCharges"] - X["avg_monthly_spend"]
        # The first year is the riskiest period.
        X["is_new_customer"] = (X["tenure"] <= 12).astype(int)
        return X


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    columns = ColumnTransformer([
        ("num", numeric_step, NUMERIC + ENGINEERED),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("engineer", FeatureEngineer()), ("columns", columns)])
