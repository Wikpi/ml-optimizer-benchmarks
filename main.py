import numpy as np

from simulations import simulate_SGD_with_momentum, simulate_Adam, simulate_RMSProp

from util.core import copy_rng
from util.plot import (
    plot_model_training_time_comparison,
    plot_model_test_accuracy_comparison,
    plot_model_test_loss_comparison,
    plot_model_training_accuracy_comparison,
    plot_model_training_loss_comparison,
    plot_model_best_epoch_comparison,
)

import config


def main() -> None:
    rng: np.random.Generator = np.random.default_rng(seed=config.RANDOM_SEED)

    _, sgd_metrics = simulate_SGD_with_momentum(copy_rng(rng))

    print("\n")

    _, rmsprop_metrics = simulate_RMSProp(copy_rng(rng))
    
    print("\n")

    _, adam_metrics = simulate_Adam(copy_rng(rng))
    
    plot_model_training_loss_comparison(sgd_metrics, rmsprop_metrics, adam_metrics)
    plot_model_test_loss_comparison(sgd_metrics, rmsprop_metrics, adam_metrics)
    plot_model_training_accuracy_comparison(sgd_metrics, rmsprop_metrics, adam_metrics)
    plot_model_test_accuracy_comparison(sgd_metrics, rmsprop_metrics, adam_metrics)

    plot_model_training_time_comparison(sgd_metrics, rmsprop_metrics, adam_metrics)
    plot_model_best_epoch_comparison(sgd_metrics, rmsprop_metrics, adam_metrics)


if __name__ == "__main__":
    main()