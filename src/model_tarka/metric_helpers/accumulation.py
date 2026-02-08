# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
from typing import List, Tuple, Dict
import numpy as np
from .metric_specs import MetricsDefinition


class MetricsAccumulator:
    """Accumulates batches for metric computation.

    Works for any deep learning problem - no domain-specific logic.
    """

    def __init__(self, metrics_def: MetricsDefinition, sample_size: int = 1):
        """
        Args:
            metrics_def: Defines what metrics to compute and how to sample
            sample_size: Number of samples to extract per batch (k)
        """
        self.metrics_def = metrics_def
        self.sample_size = sample_size

        # Loss tracking (always present)
        self.loss_sum = 0.0
        self.num_samples = 0

        # Streaming metric accumulators
        self._metric_accumulators = {}
        for spec in metrics_def.get_streaming_metrics():
            if spec.aggregator == 'weighted_avg':
                self._metric_accumulators[spec.name] = {'sum': 0.0, 'count': 0}
            elif spec.aggregator == 'max':
                self._metric_accumulators[spec.name] = {'max': float('-inf')}

        # Sampled data storage
        self._sampled_data = {field: [] for field in metrics_def.get_sampled_fields()}

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float,
                  batch_data: Dict[str, np.ndarray] = None) -> None:
        """Process a batch: compute streaming metrics and apply sampling.

        Args:
            y_true: Ground truth (always needed for metrics)
            y_pred: Predictions (always needed for metrics)
            loss: Pre-computed loss value
            batch_data: Optional additional data for sampling (e.g., {'x': x_values})
        """
        batch_size = len(y_true)

        # Track loss
        self.loss_sum += loss * batch_size
        self.num_samples += batch_size

        # Compute streaming metrics
        for spec in self.metrics_def.get_streaming_metrics():
            value = spec.compute_fn(y_true, y_pred)

            if spec.aggregator == 'weighted_avg':
                self._metric_accumulators[spec.name]['sum'] += value * batch_size
                self._metric_accumulators[spec.name]['count'] += batch_size
            elif spec.aggregator == 'max':
                self._metric_accumulators[spec.name]['max'] = max(
                    self._metric_accumulators[spec.name]['max'], value
                )

        # Apply sampling if fields are defined
        if self.metrics_def.get_sampled_fields() and self.sample_size > 0:
            # Prepare batch data for sampling
            if batch_data is None:
                batch_data = {}
            batch_data['y_true'] = y_true
            batch_data['y_pred'] = y_pred

            # Let metrics_def apply its sampling policy
            sampled = self.metrics_def.sample_batch(batch_data, self.sample_size)

            # Store sampled data (create storage dynamically for derived fields)
            for field, data in sampled.items():
                if field not in self._sampled_data:
                    self._sampled_data[field] = []
                self._sampled_data[field].append(data)

    def get_metrics(self) -> Dict[str, float]:
        """Get all accumulated streaming metrics."""
        metrics = {
            'avg_loss': self.loss_sum / self.num_samples if self.num_samples > 0 else 0.0,
            'num_samples': self.num_samples
        }

        # Aggregate streaming metrics
        for spec in self.metrics_def.get_streaming_metrics():
            if spec.aggregator == 'weighted_avg':
                acc = self._metric_accumulators[spec.name]
                metrics[spec.name] = acc['sum'] / acc['count'] if acc['count'] > 0 else 0.0
            elif spec.aggregator == 'max':
                metrics[spec.name] = self._metric_accumulators[spec.name]['max']

        # Add derived metrics
        derived = self.metrics_def.compute_derived_metrics(metrics)
        metrics.update(derived)

        return metrics

    def get_sampled_data(self) -> Dict[str, np.ndarray]:
        """Get concatenated sampled data (for visualization)."""
        result = {}
        for field, batches in self._sampled_data.items():
            if batches:
                result[field] = np.concatenate(batches)
        return result

    def reset(self) -> None:
        """Clear all accumulated data."""
        self.loss_sum = 0.0
        self.num_samples = 0

        for spec in self.metrics_def.get_streaming_metrics():
            if spec.aggregator == 'weighted_avg':
                self._metric_accumulators[spec.name] = {'sum': 0.0, 'count': 0}
            elif spec.aggregator == 'max':
                self._metric_accumulators[spec.name] = {'max': float('-inf')}

        for field in self._sampled_data:
            self._sampled_data[field].clear()


class TrainingMetricsTracker:
    """Generic training tracker - minimal sampling by default."""

    def __init__(self, metrics_def: MetricsDefinition, sample_size: int = 1):
        self.accumulator = MetricsAccumulator(metrics_def, sample_size)

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float,
                  batch_data: Dict[str, np.ndarray] = None) -> None:
        self.accumulator.add_batch(y_true, y_pred, loss, batch_data)

    def get_epoch_summary(self) -> Dict[str, float]:
        return self.accumulator.get_metrics()

    def reset_epoch(self) -> None:
        self.accumulator.reset()


class TestingMetricsTracker:
    """Generic testing tracker - more sampling for analysis."""

    def __init__(self, metrics_def: MetricsDefinition, sample_size: int = 5):
        self.accumulator = MetricsAccumulator(metrics_def, sample_size)

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float,
                  batch_data: Dict[str, np.ndarray] = None) -> None:
        self.accumulator.add_batch(y_true, y_pred, loss, batch_data)

    def get_test_summary(self) -> Dict[str, float]:
        return self.accumulator.get_metrics()

    def get_sampled_data(self) -> Dict[str, np.ndarray]:
        """Get sampled data for debug plots, visualization."""
        return self.accumulator.get_sampled_data()