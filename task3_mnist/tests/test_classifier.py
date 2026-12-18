import numpy as np
import pytest
import torch

import demo
from digit_classifier import DigitClassifier
from interface import DigitClassificationInterface
from models import CnnModel, RandomForestModel, RandomModel

ALGORITHMS = ["cnn", "rf", "rand"]


def make_image(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((28, 28, 1)).astype(np.float32)


# --- DigitClassifier: same inputs and outputs for every algorithm ---


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_predict_returns_digit(algorithm):
    result = DigitClassifier(algorithm).predict(make_image())
    assert type(result) is int
    assert 0 <= result <= 9


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_predict_does_not_change_input(algorithm):
    image = make_image()
    before = image.copy()
    DigitClassifier(algorithm).predict(image)
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_predict_accepts_nested_list(algorithm):
    image = make_image().tolist()
    result = DigitClassifier(algorithm).predict(image)
    assert type(result) is int
    assert 0 <= result <= 9


def test_unknown_algorithm():
    with pytest.raises(ValueError, match="cnn, rand, rf"):
        DigitClassifier("svm")


def test_train_not_implemented():
    with pytest.raises(NotImplementedError):
        DigitClassifier("rf").train(np.zeros((1, 28, 28, 1)), np.zeros(1))


@pytest.mark.parametrize("shape", [(28, 28), (28, 28, 3), (1, 28, 28), (784,)])
def test_wrong_shape(shape):
    with pytest.raises(ValueError, match="28, 28, 1"):
        DigitClassifier("rand").predict(np.zeros(shape))


def test_not_numeric():
    with pytest.raises(ValueError, match="numeric"):
        DigitClassifier("rand").predict(np.full((28, 28, 1), "a"))


def test_not_finite():
    image = make_image()
    image[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        DigitClassifier("rand").predict(image)


def test_custom_model_can_be_plugged_in():
    class AlwaysSeven(DigitClassificationInterface):
        def prepare(self, image):
            return image

        def predict(self, x):
            return 7

    assert DigitClassifier(model=AlwaysSeven()).predict(make_image()) == 7


# --- each model gets its own input format ---


def test_cnn_input_is_tensor():
    x = CnnModel().prepare(make_image())
    assert isinstance(x, torch.Tensor)
    assert tuple(x.shape) == (1, 1, 28, 28)


def test_rf_input_is_flat_array():
    x = RandomForestModel().prepare(make_image())
    assert x.shape == (784,)


def test_rand_input_is_center_crop():
    image = np.arange(784, dtype=np.float32).reshape(28, 28, 1)
    x = RandomModel().prepare(image)
    assert x.shape == (10, 10)
    np.testing.assert_array_equal(x, image[9:19, 9:19, 0])


def test_rf_uses_given_forest():
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(1)
    forest = RandomForestClassifier(n_estimators=5, random_state=1)
    forest.fit(rng.random((20, 784)), np.full(20, 4))
    assert RandomForestModel(forest).predict(rng.random(784)) == 4


def test_rand_is_reproducible_with_seed():
    x = RandomModel().prepare(make_image())
    first = [RandomModel(seed=3).predict(x) for _ in range(5)]
    second = [RandomModel(seed=3).predict(x) for _ in range(5)]
    assert first == second


def test_cnn_is_deterministic():
    model = CnnModel()
    x = model.prepare(make_image())
    assert model.predict(x) == model.predict(x)


def test_cnn_does_not_change_global_seed():
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    CnnModel()
    assert torch.rand(1) == expected


# --- demo script ---


def test_demo_random_image():
    assert demo.main(["--algorithm", "rand"]) == 0


def test_demo_image_file(tmp_path):
    path = tmp_path / "digit.npy"
    np.save(path, make_image()[:, :, 0])  # 28x28, demo adds the channel
    assert demo.main(["--algorithm", "rf", "--image", str(path)]) == 0


def test_demo_bad_image(tmp_path):
    path = tmp_path / "bad.npy"
    np.save(path, np.zeros((5, 5)))
    assert demo.main(["--image", str(path)]) == 1


def test_demo_missing_file():
    assert demo.main(["--image", "no_such_file.npy"]) == 1


def test_complex_pixels_rejected():
    with pytest.raises(ValueError, match="real"):
        DigitClassifier("cnn").predict(np.zeros((28, 28, 1), dtype=complex))


def test_demo_npz_file(tmp_path):
    path = tmp_path / "digit.npz"
    np.savez(path, image=np.zeros((28, 28)))
    assert demo.main(["--image", str(path)]) == 1
