
import numpy as np

import time

from framework.model import NeuralNetwork
from framework.loss import cross_entropy
from framework.optimizer import Optimizer

from util.core import check_valid_count


class TrainingMetrics:
    optimizer: Optimizer
    train_loss: np.ndarray
    train_accuracy: np.ndarray
    test_loss: np.ndarray
    test_accuracy: np.ndarray
    training_time: float


    def __init__(self, new_optimizer: Optimizer) -> None:
        if not isinstance(new_optimizer, Optimizer):
            raise ValueError("TrainingResult: provided optimizer is invalid.")
        
        self.optimizer = new_optimizer

        self.train_loss = np.array([])
        self.train_accuracy = np.array([])
        self.test_loss = np.array([])
        self.test_accuracy = np.array([])
        self.training_time = 0.0


def train_and_evaluate(framework: tuple, hyperparameters: tuple, dataset: tuple) -> tuple:
    model, optimizer = framework
    epochs, batch_size = hyperparameters
    
    if not check_valid_count(epochs):
        raise ValueError("train: epoch count must be a positive integer.")
    if not check_valid_count(batch_size):
        raise ValueError("train: batch count must be a positive integer.")
    
    train_dataset, test_dataset = dataset

    metrics: TrainingMetrics = TrainingMetrics(optimizer)
    
    for epoch in range(epochs):
        epoch_train_time: float = time.perf_counter()

        new_train_loss, new_train_accuracy = train_model(framework, batch_size, train_dataset)

        metrics.train_loss = np.append(metrics.train_loss, new_train_loss)
        metrics.train_accuracy = np.append(metrics.train_accuracy, new_train_accuracy)

        metrics.training_time += time.perf_counter() - epoch_train_time

        new_test_loss, new_test_accuracy = evaluate_model(model, batch_size, test_dataset)
        
        metrics.test_loss = np.append(metrics.test_loss, new_test_loss)
        metrics.test_accuracy = np.append(metrics.test_accuracy, new_test_accuracy)

    return model, metrics


def train_model(framework: tuple, batch_size: int, dataset: tuple) -> tuple:
    model, optimizer = framework
    
    x_train, y_train = dataset
   
    total_loss: float = 0.0
    total_correct: int = 0
    
    for batch_start in range(0, len(x_train), batch_size):
        x_batch: np.ndarray = x_train[batch_start:batch_start + batch_size]
        y_batch: np.ndarray = y_train[batch_start:batch_start + batch_size]

        probabilities: np.ndarray = model.forward(x_batch)

        loss: float = cross_entropy(probabilities, y_batch)

        predictions: np.ndarray = np.argmax(probabilities, axis=1)

        total_loss += loss * len(y_batch)
        total_correct += np.sum(predictions == y_batch)

        model.backward(probabilities, y_batch)

        optimizer.update(model)
    
    return (
        total_loss / len(x_train),
        total_correct / len(x_train),
    )


def evaluate_model(model: NeuralNetwork, batch_size: int, dataset: tuple) -> tuple:
    x_test, y_test = dataset

    total_loss: float = 0.0
    total_correct: int = 0

    for batch_start in range(0, len(x_test), batch_size):
        x_batch: np.ndarray = x_test[batch_start:batch_start + batch_size]
        y_batch: np.ndarray = y_test[batch_start:batch_start + batch_size]

        probabilities: np.ndarray = model.forward(x_batch)

        loss: float = cross_entropy(probabilities, y_batch)
        total_loss += loss * len(y_batch)

        predictions: np.ndarray = np.argmax(probabilities, axis=1)

        total_correct += np.sum(predictions == y_batch)
    
    return (
        total_loss / len(x_test),
        total_correct / len(x_test),
    )