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

    ax.set_xlabel("Epoch")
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


def plot_model_training_time_comparison(*metrics: TrainingMetrics) -> None:
    if not metrics:
        raise ValueError("No training metrics provided.")
    
    fig, ax = plt.subplots()

    optimizers: np.ndarray = np.array([])
    times: np.ndarray = np.array([])

    for metric in metrics:
        optimizers = np.append(optimizers, metric.optimizer.name)
        times = np.append(times, metric.training_time)

    ax.bar(optimizers, times, width=0.5)
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=3)
    
    ax.margins(x=0.15)

    ax.set_xlabel("Optimizer")
    ax.set_ylabel("Training Time (s)")
    ax.set_title(f"Training Time Comparison (Epochs: {len(metrics[0].train_loss)})")

    fig.tight_layout()

    save_figure(f"training-time-comparison_epochs-{len(metrics[0].train_loss)}")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_training_loss_comparison(*metrics: TrainingMetrics) -> None:
    if not metrics:
        raise ValueError("No training metrics provided.")

    fig, ax = plt.subplots()

    for metric in metrics:
        epochs = range(1, len(metric.train_loss) + 1)

        ax.plot(epochs, metric.train_loss, label=metric.optimizer.name)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss")
    ax.set_title(f"Training Loss Comparison (Epochs: {len(metrics[0].train_loss)})")

    ax.set_xlim(1, len(metrics[0].train_loss))

    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure(f"training-loss-comparison_epochs-{len(metrics[0].train_loss)}")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_test_loss_comparison(*metrics: TrainingMetrics) -> None:
    if not metrics:
        raise ValueError("No training metrics provided.")

    fig, ax = plt.subplots()

    for metric in metrics:
        epochs = range(1, len(metric.test_loss) + 1)

        ax.plot(epochs, metric.test_loss, label=metric.optimizer.name)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Loss")
    ax.set_title(f"Test Loss Comparison (Epochs: {len(metrics[0].test_loss)})")

    ax.set_xlim(1, len(metrics[0].test_loss))

    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure(f"test-loss-comparison_epochs-{len(metrics[0].test_loss)}")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_training_accuracy_comparison(*metrics: TrainingMetrics) -> None:
    if not metrics:
        raise ValueError("No training metrics provided.")

    fig, ax = plt.subplots()

    for metric in metrics:
        epochs = range(1, len(metric.train_accuracy) + 1)

        ax.plot(epochs, metric.train_accuracy, label=metric.optimizer.name)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Accuracy")
    ax.set_title(f"Training Accuracy Comparison (Epochs: {len(metrics[0].train_accuracy)})")

    ax.set_ylim(0.85, 1.0)
    ax.set_xlim(1, len(metrics[0].train_accuracy))

    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure(f"training-accuracy-comparison_epochs-{len(metrics[0].train_accuracy)}")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_test_accuracy_comparison(*metrics: TrainingMetrics) -> None:
    if not metrics:
        raise ValueError("No training metrics provided.")

    fig, ax = plt.subplots()

    for metric in metrics:
        epochs = range(1, len(metric.test_accuracy) + 1)

        ax.plot(epochs, metric.test_accuracy, label=metric.optimizer.name)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accuracy")
    ax.set_title(f"Test Accuracy Comparison (Epochs: {len(metrics[0].test_accuracy)})")

    ax.set_ylim(0.85, 1.0)
    ax.set_xlim(1, len(metrics[0].test_accuracy))

    ax.legend()
    ax.grid()
    fig.tight_layout()

    save_figure(f"test-accuracy-comparison_epochs-{len(metrics[0].test_accuracy)}")

    if config.DETAILED_DISPLAY:
        plt.show()

    plt.close(fig)


def plot_model_best_epoch_comparison(*metrics: TrainingMetrics) -> None:
    if not metrics:
        raise ValueError("No training metrics provided.")

    fig, ax = plt.subplots()

    optimizers: np.ndarray = np.array([])
    best_epochs: np.ndarray = np.array([])

    for metric in metrics:
        optimizers = np.append(optimizers, metric.optimizer.name)
        best_epochs = np.append(best_epochs, np.argmin(metric.test_loss) + 1)

    bars = ax.bar(optimizers, best_epochs, width=0.5)
    ax.bar_label(bars, fmt="%.0f", padding=3)

    ax.set_xlabel("Optimizer")
    ax.set_ylabel("Epoch")
    ax.set_title(f"Best Test Loss Epoch Comparison (Max Epochs: {len(metrics[0].test_loss)})")

    ax.margins(x=0.15)
    fig.tight_layout()

    save_figure(f"best-test-loss-epoch-comparison_epochs-{len(metrics[0].test_loss)}")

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
