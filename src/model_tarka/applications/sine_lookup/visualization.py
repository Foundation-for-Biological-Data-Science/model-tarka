# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
from typing import Dict, List, Tuple, Optional
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def create_sine_prediction_plot(
    viz_data: Dict[str, np.ndarray],
    figsize: Tuple[int, int] = (10, 8),
) -> Figure:
    """Create 2-panel figure: predictions + residuals.

    Args:
        viz_data: Dictionary with 'x', 'y_true', 'y_pred', 'residuals' keys
        figsize: Figure size in inches
        dpi: Resolution for saving

    Returns:
        Matplotlib Figure object
    """
    fig, axes = plt.subplots(2, 1, figsize=figsize)

    # Panel 1: Predictions vs Ground Truth
    plot_predictions_vs_truth(
        axes[0],
        viz_data['x'],
        viz_data['y_true'],
        viz_data['y_pred']
    )

    # Panel 2: Residuals
    plot_residuals(axes[1], viz_data['x'], viz_data['residuals'])

    plt.tight_layout()
    return fig


def plot_predictions_vs_truth(
    ax: Axes,
    x: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> None:
    """Plot sine predictions vs ground truth."""
    # Flatten arrays to 1D (handle extra dimensions from batching)
    x = x.flatten()
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    # Sort by x for smooth curves
    sort_idx = np.argsort(x)

    ax.plot(
        x[sort_idx] * np.pi,
        y_true[sort_idx],
        'r-',
        label='Ground Truth',
        linewidth=2
    )
    ax.scatter(
        x * np.pi,
        y_pred,
        c='green',
        alpha=0.5,
        s=20,
        label='Model Predictions'
    )
    ax.set_xlabel('x (radians)')
    ax.set_ylabel('sin(x)')
    ax.set_title('Model Predictions vs Ground Truth')
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_residuals(
    ax: Axes,
    x: np.ndarray,
    residuals: np.ndarray
) -> None:
    """Plot residuals as function of x position."""
    # Flatten arrays to 1D (handle extra dimensions from batching)
    x = x.flatten()
    residuals = residuals.flatten()

    ax.scatter(x * np.pi, residuals, c='blue', alpha=0.5, s=20)
    ax.axhline(y=0, color='r', linestyle='--', linewidth=1)
    ax.set_xlabel('x (radians)')
    ax.set_ylabel('Prediction Error')
    ax.set_title('Residuals (Prediction - Truth)')
    ax.grid(True, alpha=0.3)


def plot_training_loss_curve(
    batch_losses: List[Tuple[int, float]],
    save_path: Optional[Path] = None
) -> Figure:
    """Plot training loss curve over batches."""
    fig, ax = plt.subplots(figsize=(10, 6))

    if len(batch_losses) > 0:
        batches, losses = zip(*batch_losses)
        ax.plot(batches, losses, alpha=0.6)
        ax.set_xlabel('Batch Number')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss Over Time')
        ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig