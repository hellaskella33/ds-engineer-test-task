"""Classify one image from the command line.

    python demo.py --algorithm cnn
    python demo.py --algorithm rf --image digit.npy

Without --image a random 28x28x1 image is used. With --image, pass a .npy file
holding a 28x28 or 28x28x1 array.
"""

import argparse
import logging
import sys

import numpy as np

from digit_classifier import MODELS, DigitClassifier

logger = logging.getLogger("demo")


def load_image(path: str | None) -> np.ndarray:
    if path is None:
        return np.random.default_rng(0).random((28, 28, 1)).astype(np.float32)
    image = np.load(path, allow_pickle=False)
    if not isinstance(image, np.ndarray):  # a .npz archive holds several arrays
        raise TypeError(f"{path} is not a single-array .npy file")
    if image.shape == (28, 28):
        image = image[:, :, np.newaxis]  # add the channel dimension
    return image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify a 28x28x1 digit image.")
    parser.add_argument("--algorithm", choices=sorted(MODELS), default="cnn")
    parser.add_argument("--image", help="path to a .npy file (default: random image)")
    args = parser.parse_args(argv)

    try:
        image = load_image(args.image)
        digit = DigitClassifier(args.algorithm).predict(image)
    except (OSError, ValueError, TypeError) as error:
        logger.error("%s", error)
        return 1

    logger.info("%s predicts: %d", args.algorithm, digit)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
