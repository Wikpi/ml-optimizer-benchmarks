
import numpy as np

from pathlib import Path

from framework.optimizer import Optimizer
from framework.model import NeuralNetwork
from framework.core import train_and_evaluate

from util.plot import plot_model_loss, plot_model_accuracy


def simulate_neural_network(rng_seed: int, optimizer: Optimizer, hyperparameters: tuple, dataset: tuple, datapath: Path) -> dict:
    epoch_metrics: dict = {}

    epochs, batch_size, neural_network_layers, neural_network_layer_neurons = hyperparameters
    x_train, y_train, x_test, y_test = dataset

    for epoch_count in epochs:
        rng: np.random.Generator = np.random.default_rng()
        if rng_seed is not None:
            rng = np.random.default_rng(seed=rng_seed)
        
        model: NeuralNetwork = NeuralNetwork(
            rng,
            x_train.shape[1],
            neural_network_layers,
            neural_network_layer_neurons,
        )
        
        _, metrics = train_and_evaluate(
            (model, optimizer),
            (epoch_count, batch_size),
            (
                (x_train, y_train),
                (x_test, y_test),
            )
        )

        plot_model_loss(
            optimizer, 
            (metrics.train_loss, metrics.test_loss), 
            datapath / str(rng_seed),
        )
        plot_model_accuracy(
            optimizer, 
            (metrics.train_accuracy, metrics.test_accuracy), 
            datapath / str(rng_seed),
        )

        epoch_metrics[epoch_count] = metrics

    return epoch_metrics