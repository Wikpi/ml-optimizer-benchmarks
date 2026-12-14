import numpy as np

import os

import matplotlib.pyplot as plt

from framework.core import TrainingMetrics
from framework.optimizer import Optimizer

import config


def plot_model_loss(optimizer: Optimizer, loss: tuple, filepath: str | Path) -> None:
    fig, ax = plt.subplots()

    train_loss, test_loss = loss

    epochs = range(1, len(train_loss) + 1)

    ax.plot(epochs, train_loss, linestyle="-", label="Train")
    ax.plot(epochs, test_loss, linestyle="--", label="Test")

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.set_title(f"{optimizer.name} Loss Results (Epochs: {len(train_loss)})")

    ax.set_xlim(1, len(train_loss))

    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure(f"{optimizer.name}-loss_epochs-{len(train_loss)}", filepath)

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_accuracy(optimizer: Optimizer, accuracy: tuple, filepath: str | Path) -> None:
    fig, ax = plt.subplots()

    train_accuracy, test_accuracy = accuracy

    epochs = range(1, len(train_accuracy) + 1)

    ax.plot(epochs, train_accuracy, linestyle="-", label="Train")
    ax.plot(epochs, test_accuracy, linestyle="--", label="Test")

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{optimizer.name} Accuracy Results (Epochs: {len(train_accuracy)})")
    
    ax.set_ylim(0.85, 1.0)
    ax.set_xlim(1, len(train_accuracy))

    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure(f"{optimizer.name}-accuracy_epochs-{len(train_accuracy)}", filepath)

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_training_loss_comparison(behavior_metrics: dict) -> None:
    if not behavior_metrics:
        raise ValueError("No training metrics provided.")

    seeds = list(behavior_metrics.keys())
    optimizer_names = behavior_metrics[seeds[0]].keys()

    fig, ax = plt.subplots()

    for optimizer_name in optimizer_names:
        runs = []

        for seed in seeds:
            metrics = behavior_metrics[seed][optimizer_name][max(
                behavior_metrics[seed][optimizer_name]
            )]
            runs.append(metrics.train_loss)

        runs = np.array(runs)

        mean = np.mean(runs, axis=0)
        std = np.std(runs, axis=0, ddof=1)

        epochs = range(1, len(mean) + 1)

        ax.fill_between(epochs, mean - std, mean + std, alpha=0.15)
        ax.plot(epochs, mean, label=optimizer_name, linewidth=1.8)
        ax.set_xlim(1, len(mean))

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.set_title("Mean Training Loss Across Independent Runs")
    
    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure("training-loss-mean")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_test_loss_comparison(behavior_metrics: dict) -> None:
    if not behavior_metrics:
        raise ValueError("No training metrics provided.")

    seeds = list(behavior_metrics.keys())
    optimizer_names = behavior_metrics[seeds[0]].keys()

    fig, ax = plt.subplots()

    for optimizer_name in optimizer_names:
        runs = []

        for seed in seeds:
            metrics = behavior_metrics[seed][optimizer_name][max(
                behavior_metrics[seed][optimizer_name]
            )]
            runs.append(metrics.test_loss)

        runs = np.array(runs)

        mean = np.mean(runs, axis=0)
        std = np.std(runs, axis=0, ddof=1)

        epochs = range(1, len(mean) + 1)

        ax.fill_between(epochs, mean - std, mean + std, alpha=0.15)
        ax.plot(epochs, mean, label=optimizer_name, linewidth=1.8)
        ax.set_xlim(1, len(mean))

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.set_title("Mean Test Loss Across Independent Runs")
    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure("test-loss-mean")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_training_accuracy_comparison(behavior_metrics: dict) -> None:
    if not behavior_metrics:
        raise ValueError("No training metrics provided.")

    seeds = list(behavior_metrics.keys())
    optimizer_names = behavior_metrics[seeds[0]].keys()

    fig, ax = plt.subplots()

    for optimizer_name in optimizer_names:
        runs = []

        for seed in seeds:
            metrics = behavior_metrics[seed][optimizer_name][max(
                behavior_metrics[seed][optimizer_name]
            )]
            runs.append(metrics.train_accuracy)

        runs = np.array(runs)

        mean = np.mean(runs, axis=0)
        std = np.std(runs, axis=0, ddof=1)

        epochs = range(1, len(mean) + 1)

        ax.fill_between(epochs, mean - std, mean + std, alpha=0.15)
        ax.plot(epochs, mean, label=optimizer_name, linewidth=1.8)
        ax.set_xlim(1, len(mean))

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy")
    ax.set_title("Mean Training Accuracy Across Independent Runs")
    ax.set_ylim(0.85, 1.0)
    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure("training-accuracy-mean")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_test_accuracy_comparison(behavior_metrics: dict) -> None:
    if not behavior_metrics:
        raise ValueError("No training metrics provided.")

    seeds = list(behavior_metrics.keys())
    optimizer_names = behavior_metrics[seeds[0]].keys()

    fig, ax = plt.subplots()

    for optimizer_name in optimizer_names:
        runs = []

        for seed in seeds:
            metrics = behavior_metrics[seed][optimizer_name][max(
                behavior_metrics[seed][optimizer_name]
            )]
            runs.append(metrics.test_accuracy)

        runs = np.array(runs)

        mean = np.mean(runs, axis=0)
        std = np.std(runs, axis=0, ddof=1)

        epochs = range(1, len(mean) + 1)

        ax.fill_between(epochs, mean - std, mean + std, alpha=0.15)
        ax.plot(epochs, mean, label=optimizer_name, linewidth=1.8)
        ax.set_xlim(1, len(mean))

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy")
    ax.set_title("Mean Test Accuracy Across Independent Runs")
    ax.set_ylim(0.85, 1.0)
    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure("test-accuracy-mean")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_training_loss_behavior_comparison(behavior_metrics: dict) -> None:
    if not behavior_metrics:
        raise ValueError("No training metrics provided.")

    fig, ax = plt.subplots(figsize=(10, 5))

    optimizer_names: list = behavior_metrics[next(iter(behavior_metrics))].keys()
    optimizer_offsets: list = [-0.1, 0, 0.1]

    for optimizer_name in optimizer_names:
        losses: list = []

        for seed in behavior_metrics:
            optimizer_metrics = behavior_metrics[seed][optimizer_name]
            metrics = optimizer_metrics[max(optimizer_metrics)]

            losses.append(metrics.train_loss[-1])

        ax.scatter(np.arange(1, len(losses) + 1), losses, label=optimizer_name, s=45)

    ax.set_xlabel("Runs")
    ax.set_ylabel("Loss")
    ax.set_title("Final Training Loss Across Independent Runs")
    ax.set_xticks(range(1, len(behavior_metrics) + 1, 2))

    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure("training-loss-behavior-comparison")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_test_loss_behavior_comparison(behavior_metrics: dict) -> None:
    if not behavior_metrics:
        raise ValueError("No training metrics provided.")

    fig, ax = plt.subplots(figsize=(10, 5))

    optimizer_names: list = behavior_metrics[next(iter(behavior_metrics))].keys()

    for optimizer_name in optimizer_names:
        losses: list = []

        for seed in behavior_metrics:
            optimizer_metrics = behavior_metrics[seed][optimizer_name]
            metrics = optimizer_metrics[max(optimizer_metrics)]

            losses.append(metrics.test_loss[-1])

        ax.scatter(np.arange(1, len(losses) + 1), losses, label=optimizer_name, s=45)

    ax.set_xlabel("Runs")
    ax.set_ylabel("Loss")
    ax.set_title("Final Test Loss Across Independent Runs")
    ax.set_xticks(range(1, len(behavior_metrics) + 1, 2))

    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure("test-loss-behavior-comparison")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_training_time_comparison(behavior_metrics: dict) -> None:
    if not behavior_metrics:
        raise ValueError("No training metrics provided.")

    seeds = list(behavior_metrics.keys())
    optimizer_names = behavior_metrics[seeds[0]].keys()

    fig, ax = plt.subplots()

    for optimizer_name in optimizer_names:
        epoch_counts = sorted(behavior_metrics[seeds[0]][optimizer_name].keys())

        means = []
        stds = []

        for epoch_count in epoch_counts:
            times = []

            for seed in seeds:
                metrics = behavior_metrics[seed][optimizer_name][epoch_count]
                times.append(metrics.training_time)

            means.append(np.mean(times))
            stds.append(np.std(times, ddof=1))

        ax.errorbar(epoch_counts, means, yerr=stds, marker="o", capsize=4, label=optimizer_name)

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Time (s)")
    ax.set_title("Mean Training Time Across Independent Runs")
    
    ax.set_xticks(epoch_counts)
    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure("training-time-mean")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def save_figure(filename: str = "simulation-result", output_dir: str | Path = "data") -> None:
    """
    Saves the current Matplotlib figure as a PNG image.

    Args:
        `filename`: `str` -> name of the output image without the extension.
        `output_dir`: `str` -> directory in which the image is saved.
    """
    
    # Ensure that the output directory is always present relative to the current working directory.
    os.makedirs(output_dir, exist_ok=True)

    # Construct the output path and save the current figure.
    path = os.path.join(output_dir, "%s.png" % filename)

    plt.savefig(path, bbox_inches="tight")
