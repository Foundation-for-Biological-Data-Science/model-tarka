# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

from typing import List, Dict
import numpy as np
from model_tarka.metric_helpers.accumulation import TrainingMetricsTracker, TestingMetricsTracker
from model_tarka.metric_helpers.regression_metrics import RegressionMetricsDefinition 
import model_tarka.metric_helpers.regression_metrics as regm

class SineRegressionMetrics(RegressionMetricsDefinition):
    """Regression metrics with sine-specific sampling (includes x values)."""

    def __init__(self, sample_fields: List[str] = None):
        # Default: sample y_true, y_pred, AND x for sine visualization
        if sample_fields is None:
            sample_fields = ['x', 'y_true', 'y_pred']
        super().__init__(sample_fields)

    def sample_batch(self, batch_data: Dict[str, np.ndarray],
                     k: int) -> Dict[str, np.ndarray]:
        """Sample and compute residuals."""
        sampled = super().sample_batch(batch_data, k)

        # Compute residuals if we have both y_true and y_pred
        if 'y_true' in sampled and 'y_pred' in sampled:
            sampled['residuals'] = sampled['y_true'] - sampled['y_pred']

        return sampled
    

class SineTrainingMetrics(SineRegressionMetrics):
    """Metrics for training: streaming only, no sampling."""
    def __init__(self):
        # No sampling for training - only streaming metrics
        super().__init__([])


class SineTestingMetrics(SineRegressionMetrics):
    """Metrics for testing: streaming + sampling for visualization."""
    def __init__(self):
        # Sample x, y_true, y_pred for testing visualization
        super().__init__(['x', 'y_true', 'y_pred'])


class SineTrainingMetricsTracker(TrainingMetricsTracker):
    """Sine training tracker with regression metrics."""

    def __init__(self, sample_size: int = 1):
        metrics_def = SineTrainingMetrics()
        super().__init__(metrics_def, sample_size)

    def add_batch(self, x: np.ndarray, y_true: np.ndarray, # pyright: ignore[reportIncompatibleMethodOverride]
                  y_pred: np.ndarray, loss: float) -> None:
        """Sine-specific signature includes x values."""
        batch_data = {'x': x}
        super().add_batch(y_true, y_pred, loss, batch_data)

    def get_visualization_data(self) -> Dict[str, np.ndarray]:
        """Get sampled data for visualization."""
        return self.accumulator.get_sampled_data()

    def get_random_example(self, n: int = 1) -> Dict[str, np.ndarray]:
        """Sample random points from stored data."""
        viz_data = self.get_visualization_data()
        if not viz_data:
            return {}

        total_points = len(next(iter(viz_data.values())))
        sample_size = min(n, total_points)
        indices = np.random.choice(total_points, size=sample_size, replace=False)
        return {k: v[indices] for k, v in viz_data.items()}


class SineTestingMetricsTracker(TestingMetricsTracker):
    """Sine testing tracker with more comprehensive sampling."""

    def __init__(self, sample_size: int = 5):
        metrics_def = SineTestingMetrics()
        super().__init__(metrics_def, sample_size)

    def add_batch(self, x: np.ndarray, y_true: np.ndarray, # type: ignore
                  y_pred: np.ndarray, loss: float) -> None:
        """Sine-specific signature includes x values."""
        batch_data = {'x': x}
        super().add_batch(y_true, y_pred, loss, batch_data)

    def get_visualization_data(self) -> Dict[str, np.ndarray]:
        """Get sampled data for visualization."""
        return self.accumulator.get_sampled_data()

    def get_random_example(self, n: int = 1) -> Dict[str, np.ndarray]:
        """Sample random points from stored data."""
        viz_data = self.get_visualization_data()
        if not viz_data:
            return {}

        total_points = len(next(iter(viz_data.values())))
        sample_size = min(n, total_points)
        indices = np.random.choice(total_points, size=sample_size, replace=False)
        return {k: v[indices] for k, v in viz_data.items()}