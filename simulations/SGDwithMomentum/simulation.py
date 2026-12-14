from pathlib import Path

from framework.optimizer import SGDWithMomentum
from framework.data import load_mnist_data

from simulations import simulate_neural_network, project_config

from . import config as sgd_config


def simulate(rng_seed: int | None = None) -> dict:
    x_train, y_train, x_test, y_test = load_mnist_data()

    print("=" * 50)
    print(f"{'SGD WITH MOMENTUM SIMULATION':^{50}}")
    print("=" * 50)

    print("\n Framework")
    print(f" - Dataset: MNIST")

    print(f" - - Training samples: {len(x_train)}")
    print(f" - - Testing samples: {len(x_test)}")
    print(f" - - Input features: {x_train.shape[1]}")

    print(f" - Model: Neural Network")
    print(f" - Loss: Cross Entropy")
    print(f" - Optimizer: SGD With Momentum")

    print("\n Hyperparameters")
    print(f" - Random Seed: {rng_seed}")
    print(f" - Learning rate: {sgd_config.LEARNING_RATE}")
    print(f" - Momentum: {sgd_config.MOMENTUM}")
    print(f" - Epochs: {project_config.EPOCHS}")
    print(f" - Batch size: {project_config.BATCH_SIZE}")
    print(f" - Neural Network Layers: {project_config.NEURAL_NETWORK_LAYERS}")
    print(f" - Layer Neurons: {project_config.NEURAL_NETWORK_LAYER_NEURONS}")

    return simulate_neural_network(
        rng_seed,
        SGDWithMomentum(
            sgd_config.LEARNING_RATE, 
            sgd_config.MOMENTUM,
        ),
        (
            project_config.EPOCHS, 
            project_config.BATCH_SIZE, 
            project_config.NEURAL_NETWORK_LAYERS, 
            project_config.NEURAL_NETWORK_LAYER_NEURONS,
        ),
        (
            x_train, y_train, 
            x_test, y_test,
        ),
        Path(__file__).resolve().parent / "data",
    )


if __name__ == "__main__":
    simulate()