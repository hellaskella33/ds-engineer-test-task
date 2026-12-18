# MNIST classifier (OOP)

`DigitClassifier` takes the name of an algorithm (`cnn`, `rf` or `rand`) and
predicts a digit from a 28x28x1 image. Whatever the algorithm, the image goes
in the same way and the result comes out the same way: one `int` from 0 to 9.

```python
import numpy as np
from digit_classifier import DigitClassifier

image = np.zeros((28, 28, 1), dtype=np.float32)

DigitClassifier("cnn").predict(image)
DigitClassifier("rf").predict(image)
DigitClassifier("rand").predict(image)
```

## Structure

- `interface.py`: `DigitClassificationInterface`, the interface every model
  implements. It has two methods: `prepare` turns the 28x28x1 image into the
  input that model needs, and `predict` returns the digit.
- `models.py`: the three models.
  - `CnnModel`: a small PyTorch CNN. Input: a 28x28x1 tensor.
  - `RandomForestModel`: a scikit-learn random forest. Input: a flat array of 784 pixels.
  - `RandomModel`: returns a random digit. Input: the 10x10 center crop.
- `digit_classifier.py`: `DigitClassifier`. It checks the image, then calls the
  chosen model's `prepare` and `predict`. `train` raises `NotImplementedError`, as
  the task asks.

Each model converts the image to its own input format, so `DigitClassifier` has
no `if algorithm == ...` branches.

To add a new model, write a class that implements `DigitClassificationInterface`
and add one line to the `MODELS` dict in `digit_classifier.py`.

## About the models

The task says model quality isn't the focus, so nothing is trained on MNIST.
The CNN has random weights. The random forest is fit on random noise, because
scikit-learn can't predict before `fit`. Their predictions don't mean anything
yet. Trained versions can be passed in without changing any code:
`CnnModel(network=...)` and `RandomForestModel(forest=...)`.

## Setup

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Demo

```bash
python demo.py --algorithm cnn
python demo.py --algorithm rf --image digit.npy   # a 28x28 or 28x28x1 array
```

Without `--image`, it uses a random image.

## Tests

```bash
pytest
```
