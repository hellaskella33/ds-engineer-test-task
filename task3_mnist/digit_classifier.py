import numpy as np

from interface import DigitClassificationInterface
from models import CnnModel, RandomForestModel, RandomModel

IMAGE_SHAPE = (28, 28, 1)

# A new model only needs a class that implements DigitClassificationInterface
# and one line here.
MODELS: dict[str, type[DigitClassificationInterface]] = {
    "cnn": CnnModel,
    "rf": RandomForestModel,
    "rand": RandomModel,
}


class DigitClassifier:
    """Classifies a 28x28x1 image with the chosen algorithm.

    Input and output are the same for every algorithm: a 28x28x1 array in,
    one int (0-9) out.
    """

    def __init__(self, algorithm: str = "cnn", model: DigitClassificationInterface | None = None) -> None:
        if model is None:
            if algorithm not in MODELS:
                options = ", ".join(sorted(MODELS))
                raise ValueError(f"Unknown algorithm {algorithm!r}, choose one of: {options}")
            model = MODELS[algorithm]()
        self.model = model

    def predict(self, image: np.ndarray) -> int:
        image = check_image(image)
        return self.model.predict(self.model.prepare(image))

    def train(self, images: np.ndarray, labels: np.ndarray) -> None:
        raise NotImplementedError("Training is out of scope for this task")


def check_image(image: np.ndarray) -> np.ndarray:
    """Return the image as an array, or raise ValueError if it is not a
    numeric (real), finite 28x28x1 array."""
    image = np.asarray(image)
    if image.shape != IMAGE_SHAPE:
        raise ValueError(f"Expected an image of shape {IMAGE_SHAPE}, got {image.shape}")
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError(f"Expected numeric pixels, got dtype {image.dtype}")
    if np.issubdtype(image.dtype, np.complexfloating):
        raise ValueError(f"Expected real-valued pixels, got dtype {image.dtype}")
    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinite values")
    return image
