# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

from typing import List, Dict
import numpy as np
from model_tarka.metric_helpers.accumulation import TrainingMetricsTracker, TestingMetricsTracker
import model_tarka.metric_helpers.regression_metrics as regm

class SineTrainingMetricsTracker(TrainingMetricsTracker):
    """Training tracker with sine-specific visualization data.

    Extends TrainingMetricsTracker via inheritance.
    """

    def __init__(self):
        super().__init__()  # Call base class init
        self.x_batches: List[np.ndarray] = []  # Sine-specific addition

    def add_batch( # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        x: np.ndarray,           # Sine-specific: input x values
        y_true: np.ndarray,
        y_pred: np.ndarray,
        loss: float
    ) -> None:
        """Record training batch with input x values."""
        # Call parent class method
        super().add_batch(y_true, y_pred, loss)
        # Add sine-specific data
        self.x_batches.append(x.copy())

    def get_visualization_data(self) -> Dict[str, np.ndarray]:
        """Get data for sine-specific visualizations.

        Returns:
            Dictionary with x, y_true, y_pred, residuals arrays
        """
        y_true, y_pred = self.get_all_predictions()
        x_all = np.concatenate(self.x_batches)
        return {
            "x": x_all,
            "y_true": y_true,
            "y_pred": y_pred,
            "residuals": y_true - y_pred
        }
    
    def get_epoch_summary(self) -> Dict[str, float]:
        y_true, y_pred = self.accumulator.get_all_predictions()

        # base class provides num_sammples and avg_loss
        summary =  super().get_epoch_summary()

        summary['mae'] = regm.compute_mae(y_true, y_pred)
        summary['rmse'] = regm.compute_rmse(y_true, y_pred)
        summary['mse'] = regm.compute_mse(y_true, y_pred)
        summary['max_error'] = regm.compute_max_error(y_true, y_pred)

        return summary
        

    def get_random_example(self, n: int = 100) -> Dict[str, np.ndarray]:
        """Sample random points for visualization."""
        viz_data = self.get_visualization_data()
        total_points = len(viz_data["x"])
        sample_size = min(n, total_points)
        indices = np.random.choice(total_points, size=sample_size, replace=False)
        return {k: v[indices] for k, v in viz_data.items()}

    def reset_epoch(self) -> None:
        """Clear all accumulated data."""
        super().reset_epoch()
        self.x_batches.clear()


class SineTestingMetricsTracker(TestingMetricsTracker):
    """Testing tracker with sine-specific visualization data.

    Extends TestingMetricsTracker via inheritance.
    """

    def __init__(self):
        super().__init__()  # Call base class init
        self.x_batches: List[np.ndarray] = []  # Sine-specific addition

    def add_batch( # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        x: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        loss: float
    ) -> None:
        """Record test batch with input x values."""
        super().add_batch(y_true, y_pred, loss)
        self.x_batches.append(x.copy())

    def get_test_summary(self) -> Dict[str, float]:
        """Compute final test metrics."""
        y_true, y_pred = self.accumulator.get_all_predictions()

        # base class provides num_sammples and avg_loss
        summary = super().get_test_summary()

        summary['mae'] = regm.compute_mae(y_true, y_pred)
        summary['rmse'] = regm.compute_rmse(y_true, y_pred)
        summary['mse'] = regm.compute_mse(y_true, y_pred)
        summary['max_error'] =  regm.compute_max_error(y_true, y_pred)

        return summary


    def get_visualization_data(self) -> Dict[str, np.ndarray]:
        """Get data for sine-specific visualizations."""
        y_true, y_pred = self.get_all_predictions()
        x_all = np.concatenate(self.x_batches)
        return {
            "x": x_all,
            "y_true": y_true,
            "y_pred": y_pred,
            "residuals": y_true - y_pred
        }

    def get_random_example(self, n: int = 100) -> Dict[str, np.ndarray]:
        """Sample random points for visualization."""
        viz_data = self.get_visualization_data()
        total_points = len(viz_data["x"])
        sample_size = min(n, total_points)
        indices = np.random.choice(total_points, size=sample_size, replace=False)
        return {k: v[indices] for k, v in viz_data.items()}