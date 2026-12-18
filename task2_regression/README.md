# Regression on tabular data

The goal is to predict `target` from 53 anonymized features, scored by RMSE.

## What I found

The target is not hidden behind a complicated model. It is a simple formula:

```
target = feature_6² + feature_7
```

The other 51 features do not matter. The steps that led there are in
`eda.ipynb`:

- The correlations with the target are all close to zero. That is because feature 6
  is related to the target through a parabola, which a linear correlation can't see.
- Mutual information and LightGBM feature importance both point to features 6 and 7.
- Feature 6 only takes values ±√k for k = 0..99, so `feature_6²` is a whole number
  from 0 to 99. Feature 7 is between 0 and 1.
- `target - feature_6²` equals feature 7, apart from floating-point error.

So the final model is a plain linear regression on `feature_6²` and `feature_7`.
It isn't hard-coded: it learns weights of 1.0 and 1.0 by itself.

| Model | 5-fold CV RMSE |
|---|---|
| LightGBM on all features (baseline) | 0.011 |
| Linear regression on `6²` and `7` | 1.5e-13 |

For scale, the target's standard deviation is about 29.

## Files

```
eda.ipynb         exploratory data analysis
train.py          trains the model and saves model.joblib
predict.py        makes predictions for a CSV file
predictions.csv   predictions for hidden_test.csv
features.py       shared code: column names, input checks, the model
tests/            tests
requirements.txt  dependencies
```

## Setup

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put `train.csv` and `hidden_test.csv` in the `data/` folder.

## Train and predict

```bash
python train.py
python predict.py
```

By default `train.py` reads `data/train.csv` and saves `model.joblib`, and
`predict.py` reads `data/hidden_test.csv` and writes `predictions.csv`. You
can change the paths with flags, for example:

```bash
python train.py --data data/train.csv --model-out model.joblib
python predict.py --data data/hidden_test.csv --model model.joblib --out predictions.csv
```

`python train.py --compare-baseline` also prints the LightGBM score for
comparison. That takes about a minute.

Run either script with `--help` to see all options.

## Tests

```bash
pytest
```
