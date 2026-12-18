"""The three models from the task.

None of them is trained here: the task asks to focus on the predict interface,
not on model quality. A trained network or forest can be passed in instead.
"""

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from interface import DigitClassificationInterface

SEED = 42
N_CLASSES = 10
CROP_SIZE = 10


class SmallCnn(nn.Module):
    """Two conv blocks and a linear layer, enough for MNIST."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28x28 -> 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14 -> 7x7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class CnnModel(DigitClassificationInterface):
    """Convolutional network. Input: tensor of shape 1x1x28x28 (batch, channel, h, w)."""

    def __init__(self, network: nn.Module | None = None) -> None:
        if network is None:
            # same random weights every run, without touching the caller's torch seed
            with torch.random.fork_rng():
                torch.manual_seed(SEED)
                network = SmallCnn()
        self.network = network.eval()

    def prepare(self, image: np.ndarray) -> torch.Tensor:
        # PyTorch wants channels first: 28x28x1 -> 1x28x28, plus a batch dimension
        return torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)

    def predict(self, x: torch.Tensor) -> int:
        with torch.no_grad():
            scores = self.network(x)
        return int(scores.argmax(dim=1).item())


class RandomForestModel(DigitClassificationInterface):
    """Random forest. Input: 1-d array of 784 pixels."""

    def __init__(self, forest: RandomForestClassifier | None = None) -> None:
        if forest is None:
            forest = self._placeholder_forest()
        self.forest = forest

    @staticmethod
    def _placeholder_forest() -> RandomForestClassifier:
        # sklearn can't predict before fit, so fit on random noise with every digit
        # as a label. It is a stand-in until a forest trained on MNIST is passed in.
        rng = np.random.default_rng(SEED)
        x = rng.random((100, 784))
        y = np.arange(100) % N_CLASSES
        return RandomForestClassifier(n_estimators=10, random_state=SEED).fit(x, y)

    def prepare(self, image: np.ndarray) -> np.ndarray:
        return image.reshape(-1)  # reshape gives a new array, the input is untouched

    def predict(self, x: np.ndarray) -> int:
        return int(self.forest.predict(x.reshape(1, -1))[0])


class RandomModel(DigitClassificationInterface):
    """Returns a random digit. Input: 10x10 center crop of the image."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def prepare(self, image: np.ndarray) -> np.ndarray:
        start = (image.shape[0] - CROP_SIZE) // 2  # (28 - 10) // 2 = 9
        end = start + CROP_SIZE
        return image[start:end, start:end, 0].copy()

    def predict(self, x: np.ndarray) -> int:
        return int(self.rng.integers(0, N_CLASSES))
