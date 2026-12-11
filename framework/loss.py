import numpy as np


def cross_entropy(predictions: np.ndarray, labels: np.ndarray) -> float:
    predictions = np.clip(predictions, 1e-7, 1.0 - 1e-7)
    
    return -np.mean(
        np.log(predictions[np.arange(len(labels)), labels])
    )