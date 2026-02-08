# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
import numpy as np
from typing import List, Dict
from .metric_specs import MetricsDefinition, StreamingMetricSpec


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error.
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error.
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Squared Error.
    """
    return float(np.mean((y_true - y_pred) ** 2))


def compute_max_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Maximum Absolute Error.
    """
    return float(np.max(np.abs(y_true - y_pred)))



class RegressionMetricsDefinition(MetricsDefinition):
    """Standard regression metrics (MAE, MSE, RMSE, max error)."""

    def __init__(self, sample_fields: List[str] = None):
        """
        Args:
            sample_fields: Fields to sample for visualization (e.g., ['y_true', 'y_pred'])
        """
        self.sample_fields = sample_fields or []

    def get_streaming_metrics(self) -> List[StreamingMetricSpec]:
        return [
            StreamingMetricSpec('mae', compute_mae, 'weighted_avg'),
            StreamingMetricSpec('mse', compute_mse, 'weighted_avg'),
            StreamingMetricSpec('max_error', compute_max_error, 'max'),
        ]

    def get_sampled_fields(self) -> List[str]:
        return self.sample_fields

    def compute_derived_metrics(self, base_metrics: Dict[str, float]) -> Dict[str, float]:
        """Compute RMSE from MSE."""
        derived = {}
        if 'mse' in base_metrics:
            derived['rmse'] = np.sqrt(base_metrics['mse'])
        return derived