from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class DigitClassificationInterface(ABC):
    """What every digit model has to provide.

    Models want different inputs (a tensor, a flat array, a crop...), so each
    model converts the standard 28x28x1 image itself in `prepare`. That keeps
    DigitClassifier the same no matter which model is used.
    """

    @abstractmethod
    def prepare(self, image: np.ndarray) -> Any:
        """Turn a 28x28x1 image into this model's input format."""

    @abstractmethod
    def predict(self, x: Any) -> int:
        """Return the predicted digit (0-9) for an input from `prepare`."""
