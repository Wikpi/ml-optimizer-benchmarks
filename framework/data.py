import numpy as np

from tensorflow.keras.datasets import mnist


def load_mnist_data() -> tuple:
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = flatten_data(x_train, as_row=True)
    x_test = flatten_data(x_test, as_row=True)

    x_max: float = 255.0

    x_train = normalize_data(x_train, x_max)
    x_test = normalize_data(x_test, x_max)

    return x_train, y_train, x_test, y_test


def normalize_data(x: np.ndarray, x_max: float | np.ndarray | None = None) -> np.ndarray:
    x = x.astype(np.float32)

    if x_max is None:
        x_max = np.max(x, axis=1, keepdims=True)
    
    return x / x_max


def flatten_data(x: np.ndarray, as_row: bool) -> np.ndarray:
    x_flattened: np.ndarray = x.reshape(x.shape[0], -1)

    if as_row:
        return x_flattened
    return x_flattened.T