# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
from typing import List, Tuple, Dict
import numpy as np


class MetricsAccumulator:
    """Accumulates batches for metric computation.

    Works for any deep learning problem - no domain-specific logic.
    """

    def __init__(self):
        self.y_true_batches: List[np.ndarray] = []
        self.y_pred_batches: List[np.ndarray] = []
        self.losses: List[float] = []

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float) -> None:
        """Add a batch of predictions."""
        self.y_true_batches.append(y_true.copy())
        self.y_pred_batches.append(y_pred.copy())
        self.losses.append(loss)

    def get_all_predictions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Concatenate all batches."""
        return (
            np.concatenate(self.y_true_batches),
            np.concatenate(self.y_pred_batches)
        )

    def get_average_loss(self) -> float:
        """Compute average loss across batches."""
        return np.mean(self.losses) # type: ignore

    def reset(self) -> None:
        """Clear accumulated data."""
        self.y_true_batches.clear()
        self.y_pred_batches.clear()
        self.losses.clear()

    def __len__(self) -> int:
        """Number of accumulated batches."""
        return len(self.y_true_batches)


class TrainingMetricsTracker:
    """Generic training metrics tracker.

    Oriented towards regression problems.
    """

    def __init__(self):
        self.accumulator = MetricsAccumulator()  # Composition

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float) -> None:
        """Record a training batch."""
        self.accumulator.add_batch(y_true, y_pred, loss)

    def get_all_predictions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get all accumulated predictions."""
        return self.accumulator.get_all_predictions()

    def get_epoch_summary(self) -> Dict[str, float]:
        """Compute metrics for the epoch."""
        y_true, y_pred = self.accumulator.get_all_predictions()
        return {
            'avg_loss': self.accumulator.get_average_loss(),
            'num_samples': len(y_true)
        }

    def reset_epoch(self) -> None:
        """Clear data for next epoch.
        

        Oriented towards regression problems.
        
        """
        self.accumulator.reset()


class TestingMetricsTracker:
    """Generic testing metrics tracker."""

    def __init__(self):
        self.accumulator = MetricsAccumulator()  # Composition

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float) -> None:
        """Record a test batch."""
        self.accumulator.add_batch(y_true, y_pred, loss)

    def get_all_predictions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get all accumulated predictions."""
        return self.accumulator.get_all_predictions()

    def get_test_summary(self) -> Dict[str, float]:
        """Compute final test metrics."""
        y_true, y_pred = self.accumulator.get_all_predictions()
        return {
            'avg_loss': self.accumulator.get_average_loss(),
            'num_samples': len(y_true)
        }