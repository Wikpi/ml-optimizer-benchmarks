import numpy as np


def rectified_linear_unit(x: np.ndarray, backward: bool = False) -> np.ndarray:
    if backward:
        return (x > 0).astype(np.float32)
    return np.maximum(0, x)


def softmax(x: np.ndarray, backward: bool = False) -> np.ndarray:
    x = x - np.max(x, axis=1, keepdims=True)

    exp_x = np.exp(x)

    return exp_x / np.sum(exp_x, axis=1, keepdims=True) 