# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

from typing import List, Dict, Callable, Tuple, Optional
import numpy as np
from dataclasses import dataclass


@dataclass
class StreamingMetricSpec:
    """Specification for a metric computed on-the-fly."""
    name: str
    compute_fn: Callable[[np.ndarray, np.ndarray], float]
    aggregator: str  # 'weighted_avg' or 'max'


class MetricsDefinition:
    """Base class defining what metrics to compute and how to sample data.

    Subclasses specify application-specific metrics (e.g., regression, classification).
    """

    def get_streaming_metrics(self) -> List[StreamingMetricSpec]:
        """Return list of streaming metrics to compute per batch.

        Returns:
            List of (name, compute_fn, aggregator) tuples
        """
        raise NotImplementedError

    def get_sampled_fields(self) -> List[str]:
        """Return list of field names to sample and store.

        Examples: ['y_true', 'y_pred', 'x', 'residuals']
        """
        raise NotImplementedError

    def sample_batch(self, batch_data: Dict[str, np.ndarray],
                     k: int) -> Dict[str, np.ndarray]:
        """Apply sampling policy to extract k samples from batch.

        Args:
            batch_data: Dictionary with fields like 'y_true', 'y_pred', 'x'
            k: Number of samples to extract

        Returns:
            Dictionary with same keys but sampled arrays
        """
        # Default: take last k samples
        sampled = {}
        for field in self.get_sampled_fields():
            if field in batch_data:
                sampled[field] = batch_data[field][-k:].copy()
        return sampled

    def compute_derived_metrics(self, base_metrics: Dict[str, float]) -> Dict[str, float]:
        """Compute metrics derived from streaming metrics.

        Example: RMSE = sqrt(MSE)

        Args:
            base_metrics: Results from streaming metrics

        Returns:
            Additional derived metrics to include
        """
        return {}  # No derived metrics by default

