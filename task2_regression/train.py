"""Train the model and save it to disk.

Example:
    python train.py --data data/train.csv --model-out model.joblib
    python train.py --compare-baseline   # also cross-validate LightGBM on all features
"""

import argparse
import logging
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score

from features import FEATURE_COLUMNS, TARGET, build_model, validate_columns

log = logging.getLogger("train")
SEED = 42


def cv_rmse(model, X: pd.DataFrame, y: pd.Series, folds: int) -> float:
    """Mean RMSE over K shuffled folds."""
    cv = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    return float(-scores.mean())


def baseline_model():
    """A strong 'no insight' model: gradient boosting on all 53 raw features."""
    from lightgbm import LGBMRegressor  # only needed for the comparison

    return LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=SEED, verbose=-1)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the regression model.")
    parser.add_argument("--data", default="data/train.csv", help="training CSV with a 'target' column")
    parser.add_argument("--model-out", default="model.joblib", help="where to save the trained model")
    parser.add_argument("--folds", type=int, default=5, help="number of cross-validation folds")
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="also report CV RMSE of LightGBM on all features (takes about a minute)",
    )
    args = parser.parse_args(argv)
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        df = pd.read_csv(args.data)
        validate_columns(df, need_target=True)
    except (OSError, ValueError) as err:
        log.error("Can't load training data from %s: %s", args.data, err)
        sys.exit(1)

    X, y = df[FEATURE_COLUMNS], df[TARGET]
    log.info("Loaded %d rows from %s", len(df), args.data)

    if args.compare_baseline:
        log.info(
            "Baseline CV RMSE (LightGBM, all features): %.6f", cv_rmse(baseline_model(), X, y, args.folds)
        )

    model = build_model()
    log.info("Model CV RMSE (linear on 6^2 and 7):         %.3e", cv_rmse(model, X, y, args.folds))

    model.fit(X, y)
    reg = model.named_steps["regression"]
    log.info(
        "Learned: target = %.6f * f6^2 + %.6f * f7 + %.2e",
        reg.coef_[0],
        reg.coef_[1],
        reg.intercept_,
    )
    train_rmse = np.sqrt(np.mean((model.predict(X) - y) ** 2))
    log.info("Train RMSE: %.3e", train_rmse)

    joblib.dump(model, args.model_out)
    log.info("Saved model to %s", args.model_out)


if __name__ == "__main__":
    main()
