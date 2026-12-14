import numpy as np

from pathlib import Path

from simulations import simulate_SGD_with_momentum, simulate_Adam, simulate_RMSProp

from util.plot import (
    plot_model_test_accuracy_comparison,
    plot_model_test_loss_comparison,
    plot_model_training_accuracy_comparison,
    plot_model_training_loss_comparison,
    plot_model_training_loss_behavior_comparison,
    plot_model_test_loss_behavior_comparison,
    plot_model_training_time_comparison,
)

from simulations import project_config


def main() -> None:
    behavior_metrics: dict = {}

    simulations: list = [
        simulate_SGD_with_momentum,
        simulate_RMSProp,
        simulate_Adam,
    ]

    for random_seed in project_config.RANDOM_SEEDS:
        behavior_metrics[random_seed] = {}

        for simulate in simulations:
            simulation_metrics: dict = simulate(random_seed)

            optimizer_name = next(iter(simulation_metrics.values())).optimizer.name

            behavior_metrics[random_seed][optimizer_name] = simulation_metrics

        # epoch_metrics: list = []

        # for optimizer_metrics in behavior_metrics[random_seed].values():
        #     epoch_metrics.append(optimizer_metrics[project_config.EPOCHS[-1]])

        # filepath: Path = Path("data") / "run" / str(random_seed)

        # plot_model_training_loss_comparison(epoch_metrics, filepath)
        # plot_model_test_loss_comparison(epoch_metrics, filepath)
        # plot_model_training_accuracy_comparison(epoch_metrics, filepath)
        # plot_model_test_accuracy_comparison(epoch_metrics, filepath)

    plot_model_training_loss_comparison(behavior_metrics)
    plot_model_test_loss_comparison(behavior_metrics)
    plot_model_training_accuracy_comparison(behavior_metrics)
    plot_model_test_accuracy_comparison(behavior_metrics)

    plot_model_training_loss_behavior_comparison(behavior_metrics)
    plot_model_test_loss_behavior_comparison(behavior_metrics)
    plot_model_training_time_comparison(behavior_metrics)

    print("\nFinal Train and Test Loss (Mean +- STD):")
    for optimizer_name in behavior_metrics[next(iter(behavior_metrics))].keys():
        train_losses = []
        test_losses = []

        for seed in project_config.RANDOM_SEEDS:
            metrics = behavior_metrics[seed][optimizer_name][project_config.EPOCHS[-1]]

            train_losses.append(metrics.train_loss[-1])
            test_losses.append(metrics.test_loss[-1])

        print(f" - {optimizer_name}:")
        print(f" - - Train: {np.mean(train_losses):.5f} +- {np.std(train_losses, ddof=1):.5f}")
        print(f" - - Test: {np.mean(test_losses):.5f} +- {np.std(test_losses, ddof=1):.5f}")


if __name__ == "__main__":
    main()