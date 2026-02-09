"""MNIST-specific metrics trackers."""

from typing import List
import numpy as np

from model_tarka.metric_helpers.classification_metrics import ClassificationMetricsDefinition
from model_tarka.metric_helpers.accumulation import TrainingMetricsTracker, TestingMetricsTracker


class MNISTClassificationMetrics(ClassificationMetricsDefinition):
    """Classification metrics for MNIST (10 classes)."""

    def __init__(self, sample_fields: List[str] = []):
        """Initialize MNIST metrics.

        Args:
            sample_fields: Fields to sample for visualization
        """
        super().__init__(num_classes=10, sample_fields=sample_fields)


class MNISTTrainingMetrics(MNISTClassificationMetrics):
    """Metrics definition for MNIST training phase.

    Does not sample data during training.
    """

    def __init__(self):
        super().__init__(sample_fields=[])


class MNISTTestingMetrics(MNISTClassificationMetrics):
    """Metrics definition for MNIST testing phase.

    Samples predictions, ground truth, and images for visualization.
    """

    def __init__(self):
        super().__init__(sample_fields=['x', 'y_true', 'y_pred'])


class MNISTTrainingMetricsTracker(TrainingMetricsTracker):
    """Metrics tracker for MNIST training phase."""

    def __init__(self):
        metrics_def = MNISTTrainingMetrics()
        super().__init__(metrics_def)

    def add_batch(self, x: np.ndarray, y_true: np.ndarray,
                  y_pred: np.ndarray, loss: float):
        """Add a training batch to metrics accumulator.

        Args:
            x: Input images (batch_size, 1, 28, 28)
            y_true: Ground truth labels (batch_size,)
            y_pred: Predicted logits (batch_size, 10)
            loss: Batch loss value
        """
        # Convert logits to class predictions
        y_pred_classes = np.argmax(y_pred, axis=1)

        batch_data = {'x': x}
        super().add_batch(y_true, y_pred_classes, loss, batch_data)


class MNISTTestingMetricsTracker(TestingMetricsTracker):
    """Metrics tracker for MNIST testing phase."""

    def __init__(self, sample_size: int = 16):
        """Initialize testing metrics tracker.

        Args:
            sample_size: Number of samples to collect for visualization
        """
        metrics_def = MNISTTestingMetrics()
        super().__init__(metrics_def, sample_size)

    def add_batch(self, x: np.ndarray, y_true: np.ndarray,
                  y_pred: np.ndarray, loss: float):
        """Add a testing batch to metrics accumulator.

        Args:
            x: Input images (batch_size, 1, 28, 28)
            y_true: Ground truth labels (batch_size,)
            y_pred: Predicted logits (batch_size, 10)
            loss: Batch loss value
        """
        # Convert logits to class predictions
        y_pred_classes = np.argmax(y_pred, axis=1)

        batch_data = {'x': x}
        super().add_batch(y_true, y_pred_classes, loss, batch_data)
