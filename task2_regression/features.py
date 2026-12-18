"""Shared pieces for train.py and predict.py: column names, input checks and the model.

The EDA notebook shows that the target is exactly `feature_6 ** 2 + feature_7`.
So the model is a linear regression on two inputs: feature 6 squared and feature 7.
It learns coefficients of 1 and 1 (and an intercept of 0) from the data by itself.
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

FEATURE_COLUMNS = [str(i) for i in range(53)]
TARGET = "target"


def validate_columns(df: pd.DataFrame, need_target: bool) -> None:
    """Fail early with a clear message if the CSV doesn't look like the task data."""
    expected = FEATURE_COLUMNS + ([TARGET] if need_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Input is missing columns: {missing}")
    if df[expected].isna().any().any():
        raise ValueError("Input has missing values, which this model can't handle.")


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the two model inputs. Returns a new frame; `df` is not changed."""
    return pd.DataFrame({"6_squared": df["6"] ** 2, "7": df["7"]})


def build_model() -> Pipeline:
    """Feature step + linear regression, saved together so predict.py can't get them out of sync."""
    return Pipeline(
        [
            ("features", FunctionTransformer(make_features)),
            ("regression", LinearRegression()),
        ]
    )
