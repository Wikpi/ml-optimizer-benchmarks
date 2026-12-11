import numpy as np

from pathlib import Path

from framework.optimizer import Adam
from framework.model import NeuralNetwork
from framework.data import load_mnist_data
from framework.core import train_and_evaluate

from util.plot import plot_model_loss, plot_model_accuracy

from . import config as adam_config
import config as project_config


def simulate(rng: np.random.Generator | None = None) -> None:
    if rng is None:
        rng = np.random.default_rng()

    x_train, y_train, x_test, y_test = load_mnist_data()

    print("=" * 50)
    print(f"{'ADAM SIMULATION':^{50}}")
    print("=" * 50)

    print("\n Framework")
    print(f" - Dataset: MNIST")

    print(f" - - Training samples: {len(x_train)}")
    print(f" - - Testing samples: {len(x_test)}")
    print(f" - - Input features: {x_train.shape[1]}")

    print(f" - Model: Neural Network")
    print(f" - Loss: Cross Entropy")
    print(f" - Optimizer: Adam")

    print("\n Hyperparameters")
    print(f" - Learning rate: {adam_config.LEARNING_RATE}")
    print(f" - Epsilon: {adam_config.EPSILON}")
    print(f" - First moment decay rate: {adam_config.FIRST_MOMENT_DECAY_RATE}")
    print(f" - Second moment decay rate: {adam_config.SECOND_MOMENT_DECAY_RATE}")
    print(f" - Epochs: {project_config.EPOCHS}")
    print(f" - Batch size: {project_config.BATCH_SIZE}")
    print(f" - Neural Network Layers: {project_config.NEURAL_NETWORK_LAYERS}")
    print(f" - Layer Neurons: {project_config.NEURAL_NETWORK_LAYER_NEURONS}")

    model: NeuralNetwork = NeuralNetwork(
        rng,
        x_train.shape[1],
        project_config.NEURAL_NETWORK_LAYERS,
        project_config.NEURAL_NETWORK_LAYER_NEURONS,
    )
    optimizer: Adam = Adam(
        adam_config.LEARNING_RATE,
        adam_config.EPSILON,
        adam_config.FIRST_MOMENT_DECAY_RATE,
        adam_config.SECOND_MOMENT_DECAY_RATE,
    )

    print("\n Starting training...")
    
    model, metrics = train_and_evaluate(
        (model, optimizer),
        (project_config.EPOCHS, project_config.BATCH_SIZE),
        (
            (x_train, y_train),
            (x_test, y_test),
        )
    )

    print("\n Training completed.")

    plot_model_loss(
        optimizer, 
        (metrics.train_loss, metrics.test_loss), 
        Path(__file__).resolve().parent / "data",
    )
    plot_model_accuracy(
        optimizer, 
        (metrics.train_accuracy, metrics.test_accuracy), 
        Path(__file__).resolve().parent / "data",
    )


    print("\n Simulation completed.")
    print("=" * 50)

    return model, metrics


if __name__ == "__main__":
    simulate()