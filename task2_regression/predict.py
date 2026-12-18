"""Predict the target for new data with a model saved by train.py.

Example:
    python predict.py --data data/hidden_test.csv --model model.joblib --out predictions.csv
"""

import argparse
import logging
import pickle
import sys

import joblib
import pandas as pd

from features import FEATURE_COLUMNS, TARGET, validate_columns

log = logging.getLogger("predict")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict the target for a CSV file.")
    parser.add_argument("--data", default="data/hidden_test.csv", help="CSV with the 53 feature columns")
    parser.add_argument("--model", default="model.joblib", help="model saved by train.py")
    parser.add_argument("--out", default="predictions.csv", help="where to write the predictions")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # joblib uses pickle, so only load model files you produced yourself with train.py.
    try:
        model = joblib.load(args.model)
    except (OSError, EOFError, KeyError, ValueError, pickle.UnpicklingError) as err:  # missing or broken file
        log.error("Can't load model from %s (run train.py first): %s", args.model, err)
        sys.exit(1)

    try:
        df = pd.read_csv(args.data)
        validate_columns(df, need_target=False)
    except (OSError, ValueError) as err:
        log.error("Can't load data from %s: %s", args.data, err)
        sys.exit(1)

    # One prediction per input row, in the same order as the input file.
    predictions = pd.DataFrame({TARGET: model.predict(df[FEATURE_COLUMNS])})
    predictions.to_csv(args.out, index=False)
    log.info("Wrote %d predictions to %s", len(predictions), args.out)


if __name__ == "__main__":
    main()
