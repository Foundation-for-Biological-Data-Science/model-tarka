"""Visualization utilities for MNIST classification results."""

from typing import Dict, Tuple
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns


def create_mnist_visualization(
    viz_data: Dict[str, np.ndarray],
    figsize: Tuple[int, int] = (12, 10)
) -> Figure:
    """Create comprehensive MNIST classification visualization.

    Creates a 2x2 grid with:
    - Confusion matrix heatmap
    - Sample predictions grid
    - Per-class accuracy bar chart
    - Empty panel (reserved for future use)

    Args:
        viz_data: Dictionary containing:
            - 'y_true': Ground truth labels (N,)
            - 'y_pred': Predicted labels (N,)
            - 'x': Input images (N, 1, 28, 28)
        figsize: Figure size

    Returns:
        Matplotlib Figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Panel 1: Confusion matrix
    plot_confusion_matrix(axes[0, 0], viz_data['y_true'], viz_data['y_pred'])

    # Panel 2: Sample predictions
    plot_sample_predictions(axes[0, 1], viz_data['x'],
                           viz_data['y_true'], viz_data['y_pred'])

    # Panel 3: Per-class accuracy
    plot_class_accuracy(axes[1, 0], viz_data['y_true'], viz_data['y_pred'])

    # Panel 4: Empty (reserved)
    axes[1, 1].axis('off')

    plt.tight_layout()
    return fig


def plot_confusion_matrix(ax, y_true: np.ndarray, y_pred: np.ndarray):
    """Plot confusion matrix heatmap.

    Args:
        ax: Matplotlib axes
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)
    """
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)

    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                cbar_kws={'label': 'Count'})

    ax.set_xlabel('Predicted Label', fontsize=10)
    ax.set_ylabel('True Label', fontsize=10)
    ax.set_title('Confusion Matrix', fontsize=12, fontweight='bold')


def plot_sample_predictions(ax, x: np.ndarray, y_true: np.ndarray,
                           y_pred: np.ndarray, n_samples: int = 16):
    """Plot grid of sample images with predictions.

    Displays first n_samples images in a 4x4 grid, annotated with
    true and predicted labels. Incorrect predictions are highlighted in red.

    Args:
        ax: Matplotlib axes
        x: Input images (N, 1, 28, 28)
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)
        n_samples: Number of samples to display (default 16 for 4x4 grid)
    """
    # Limit to available samples
    n_samples = min(n_samples, len(x))

    # Create subplot grid within the axes
    ax.axis('off')

    # Calculate grid dimensions
    grid_size = int(np.ceil(np.sqrt(n_samples)))

    for i in range(n_samples):
        # Create sub-axes for each image
        sub_ax = ax.inset_axes([
            (i % grid_size) / grid_size,
            1 - ((i // grid_size) + 1) / grid_size,
            1 / grid_size,
            1 / grid_size
        ])

        # Display image
        img = x[i, 0, :, :]  # Remove channel dimension
        sub_ax.imshow(img, cmap='gray')
        sub_ax.axis('off')

        # Add label
        true_label = y_true[i]
        pred_label = y_pred[i]
        is_correct = true_label == pred_label

        color = 'green' if is_correct else 'red'
        label_text = f'T:{true_label} P:{pred_label}'

        sub_ax.text(0.5, -0.1, label_text,
                   transform=sub_ax.transAxes,
                   ha='center', va='top',
                   fontsize=7, color=color, fontweight='bold')

    ax.set_title('Sample Predictions', fontsize=12, fontweight='bold', pad=10)


def plot_class_accuracy(ax, y_true: np.ndarray, y_pred: np.ndarray):
    """Plot per-class accuracy bar chart.

    Args:
        ax: Matplotlib axes
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)
    """
    from model_tarka.metric_helpers.classification_metrics import compute_per_class_accuracy

    num_classes = 10
    per_class_acc = compute_per_class_accuracy(y_true, y_pred, num_classes)

    # Extract class indices and accuracies
    classes = sorted(per_class_acc.keys())
    accuracies = [per_class_acc[c] for c in classes]

    # Create bar chart
    bars = ax.bar(classes, accuracies, color='steelblue', alpha=0.7)

    # Color bars based on accuracy threshold
    for bar, acc in zip(bars, accuracies):
        if acc < 0.8:
            bar.set_color('red')
        elif acc < 0.9:
            bar.set_color('orange')

    ax.set_xlabel('Class', fontsize=10)
    ax.set_ylabel('Accuracy', fontsize=10)
    ax.set_title('Per-Class Accuracy', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.set_xticks(classes)
    ax.grid(axis='y', alpha=0.3)

    # Add horizontal line at 90% accuracy
    ax.axhline(y=0.9, color='gray', linestyle='--', linewidth=1, alpha=0.5)
