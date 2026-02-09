"""Generic classification metrics for model_tarka framework.

This module provides framework-agnostic classification metrics that operate on
NumPy arrays. All functions accept predictions as class labels (not probabilities).
"""

from typing import Dict, List
import numpy as np

from .metric_specs import MetricsDefinition, StreamingMetricSpec


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy.

    Args:
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)

    Returns:
        Accuracy as fraction in [0, 1]
    """
    return float(np.mean(y_true == y_pred))


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                             num_classes: int) -> np.ndarray:
    """Compute confusion matrix.

    Args:
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)
        num_classes: Number of classes

    Returns:
        Confusion matrix of shape (num_classes, num_classes)
        Entry [i, j] is count of true class i predicted as class j
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        cm[true_label, pred_label] += 1
    return cm


def compute_per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                               num_classes: int) -> Dict[int, float]:
    """Compute accuracy for each class separately.

    Args:
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)
        num_classes: Number of classes

    Returns:
        Dictionary mapping class index to accuracy
    """
    per_class_acc = {}
    for class_idx in range(num_classes):
        mask = y_true == class_idx
        if mask.sum() > 0:
            per_class_acc[class_idx] = float(np.mean(y_pred[mask] == class_idx))
        else:
            per_class_acc[class_idx] = 0.0
    return per_class_acc


def compute_weighted_precision(y_true: np.ndarray, y_pred: np.ndarray,
                               num_classes: int) -> float:
    """Compute weighted average precision across all classes.

    Args:
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)
        num_classes: Number of classes

    Returns:
        Weighted precision in [0, 1]
    """
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)

    precisions = []
    weights = []

    for class_idx in range(num_classes):
        # Precision: TP / (TP + FP)
        tp = cm[class_idx, class_idx]
        fp = cm[:, class_idx].sum() - tp

        if tp + fp > 0:
            precision = tp / (tp + fp)
        else:
            precision = 0.0

        # Weight by true class frequency
        class_count = cm[class_idx, :].sum()

        precisions.append(precision)
        weights.append(class_count)

    if sum(weights) == 0:
        return 0.0

    return float(np.average(precisions, weights=weights))


def compute_weighted_recall(y_true: np.ndarray, y_pred: np.ndarray,
                            num_classes: int) -> float:
    """Compute weighted average recall across all classes.

    Args:
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)
        num_classes: Number of classes

    Returns:
        Weighted recall in [0, 1]
    """
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)

    recalls = []
    weights = []

    for class_idx in range(num_classes):
        # Recall: TP / (TP + FN)
        tp = cm[class_idx, class_idx]
        fn = cm[class_idx, :].sum() - tp

        if tp + fn > 0:
            recall = tp / (tp + fn)
        else:
            recall = 0.0

        # Weight by true class frequency
        class_count = cm[class_idx, :].sum()

        recalls.append(recall)
        weights.append(class_count)

    if sum(weights) == 0:
        return 0.0

    return float(np.average(recalls, weights=weights))


def compute_weighted_f1(y_true: np.ndarray, y_pred: np.ndarray,
                        num_classes: int) -> float:
    """Compute weighted average F1 score across all classes.

    Args:
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)
        num_classes: Number of classes

    Returns:
        Weighted F1 score in [0, 1]
    """
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)

    f1_scores = []
    weights = []

    for class_idx in range(num_classes):
        tp = cm[class_idx, class_idx]
        fp = cm[:, class_idx].sum() - tp
        fn = cm[class_idx, :].sum() - tp

        # Precision and recall
        if tp + fp > 0:
            precision = tp / (tp + fp)
        else:
            precision = 0.0

        if tp + fn > 0:
            recall = tp / (tp + fn)
        else:
            recall = 0.0

        # F1 score
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0

        # Weight by true class frequency
        class_count = cm[class_idx, :].sum()

        f1_scores.append(f1)
        weights.append(class_count)

    if sum(weights) == 0:
        return 0.0

    return float(np.average(f1_scores, weights=weights))


class ClassificationMetricsDefinition(MetricsDefinition):
    """Generic classification metrics definition.

    Provides streaming metrics (accuracy, precision, recall, F1) and derived
    metrics (per-class accuracy from confusion matrix).
    """

    def __init__(self, num_classes: int, sample_fields: List[str] = []):
        """Initialize classification metrics.

        Args:
            num_classes: Number of classes in the classification problem
            sample_fields: Fields to sample for visualization (e.g. ['y_true', 'y_pred'])
        """
        self.num_classes = num_classes
        self.sample_fields = sample_fields

    def get_streaming_metrics(self) -> List[StreamingMetricSpec]:
        """Get list of metrics that can be computed in streaming fashion.

        Returns:
            List of StreamingMetricSpec objects
        """
        return [
            StreamingMetricSpec('accuracy', compute_accuracy, 'weighted_avg'),
            StreamingMetricSpec('weighted_precision',
                              lambda yt, yp: compute_weighted_precision(yt, yp, self.num_classes),
                              'weighted_avg'),
            StreamingMetricSpec('weighted_recall',
                              lambda yt, yp: compute_weighted_recall(yt, yp, self.num_classes),
                              'weighted_avg'),
            StreamingMetricSpec('weighted_f1',
                              lambda yt, yp: compute_weighted_f1(yt, yp, self.num_classes),
                              'weighted_avg'),
        ]

    def get_sampled_fields(self) -> List[str]:
        """Return list of field names to sample for visualization.

        Returns:
            List of field names
        """
        return self.sample_fields

    def compute_derived_metrics(self, base_metrics: Dict[str, float]) -> Dict[str, float]:
        """Compute derived metrics from streaming metrics.

        For classification, there are no derived metrics to compute from
        streaming metrics. Per-class accuracy can be computed from sampled
        data during visualization.

        Args:
            base_metrics: Results from streaming metrics

        Returns:
            Empty dictionary (no derived metrics)
        """
        return {}
