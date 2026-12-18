import numpy as np
import pandas as pd
import pytest

import predict
import train
from features import (
    FEATURE_COLUMNS,
    TARGET,
    build_model,
    make_features,
    validate_columns,
)


def fake_data(rows: int = 300, seed: int = 0, with_target: bool = True) -> pd.DataFrame:
    """Small dataset with the same layout and the same target rule as train.csv."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.uniform(0, 15, size=(rows, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df["6"] = np.sqrt(rng.integers(0, 100, rows)) * rng.choice([-1, 1], rows)
    df["7"] = rng.uniform(0, 1, rows)
    if with_target:
        df[TARGET] = df["6"] ** 2 + df["7"]
    return df


def test_make_features_squares_feature_6():
    df = pd.DataFrame({"6": [-3.0, 2.0], "7": [0.5, 0.1]})
    out = make_features(df)
    assert list(out.columns) == ["6_squared", "7"]
    assert out["6_squared"].tolist() == [9.0, 4.0]
    assert out["7"].tolist() == [0.5, 0.1]


def test_make_features_does_not_change_input():
    df = pd.DataFrame({"6": [-3.0], "7": [0.5]})
    make_features(df)
    assert df["6"].tolist() == [-3.0]


def test_validate_columns_reports_missing_columns():
    df = fake_data(rows=5).drop(columns=["6", TARGET])
    with pytest.raises(ValueError, match="6"):
        validate_columns(df, need_target=True)


def test_validate_columns_rejects_missing_values():
    df = fake_data(rows=5)
    df.loc[0, "7"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        validate_columns(df, need_target=True)


def test_model_learns_the_formula():
    df = fake_data()
    model = build_model().fit(df[FEATURE_COLUMNS], df[TARGET])
    reg = model.named_steps["regression"]
    assert reg.coef_ == pytest.approx([1.0, 1.0], abs=1e-9)
    assert reg.intercept_ == pytest.approx(0.0, abs=1e-9)


def test_train_then_predict_end_to_end(tmp_path):
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    model_path = tmp_path / "model.joblib"
    out_csv = tmp_path / "predictions.csv"

    fake_data(seed=1).to_csv(train_csv, index=False)
    test_df = fake_data(rows=50, seed=2, with_target=False)
    test_df.to_csv(test_csv, index=False)

    train.main(["--data", str(train_csv), "--model-out", str(model_path), "--folds", "3"])
    predict.main(["--data", str(test_csv), "--model", str(model_path), "--out", str(out_csv)])

    preds = pd.read_csv(out_csv)
    assert list(preds.columns) == [TARGET]
    assert len(preds) == 50
    expected = test_df["6"] ** 2 + test_df["7"]
    assert np.allclose(preds[TARGET], expected, atol=1e-6)


def test_predict_fails_cleanly_without_model(tmp_path):
    test_csv = tmp_path / "test.csv"
    fake_data(rows=5, with_target=False).to_csv(test_csv, index=False)
    with pytest.raises(SystemExit):
        predict.main(["--data", str(test_csv), "--model", str(tmp_path / "nope.joblib")])


def test_predict_fails_cleanly_with_broken_model(tmp_path):
    test_csv = tmp_path / "test.csv"
    model_path = tmp_path / "broken.joblib"
    fake_data(rows=5, with_target=False).to_csv(test_csv, index=False)
    model_path.write_bytes(b"not a model")
    with pytest.raises(SystemExit):
        predict.main(["--data", str(test_csv), "--model", str(model_path)])
