# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
"""Tests for generic accumulation classes."""

import numpy as np
from model_tarka.metric_helpers.accumulation import (
    MetricsAccumulator,
    TrainingMetricsTracker,
    TestingMetricsTracker
)


class TestMetricsAccumulator:
    """Test suite for MetricsAccumulator."""

    def test_initial_state(self):
        """Test accumulator starts empty."""
        acc = MetricsAccumulator()
        assert len(acc) == 0
        assert len(acc.y_true_batches) == 0
        assert len(acc.y_pred_batches) == 0
        assert len(acc.losses) == 0

    def test_add_single_batch(self):
        """Test adding a single batch."""
        acc = MetricsAccumulator()
        y_true = np.array([1.0, 2.0])
        y_pred = np.array([1.1, 2.1])
        loss = 0.05

        acc.add_batch(y_true, y_pred, loss)

        assert len(acc) == 1
        assert acc.get_average_loss() == 0.05
        assert len(acc.y_true_batches) == 1
        assert len(acc.y_pred_batches) == 1
        assert len(acc.losses) == 1

    def test_add_multiple_batches(self):
        """Test adding multiple batches."""
        acc = MetricsAccumulator()

        acc.add_batch(np.array([1.0, 2.0]), np.array([1.1, 2.1]), 0.1)
        acc.add_batch(np.array([3.0, 4.0]), np.array([3.2, 4.2]), 0.2)
        acc.add_batch(np.array([5.0, 6.0]), np.array([5.3, 6.3]), 0.3)

        assert len(acc) == 3
        # Average loss = (0.1 + 0.2 + 0.3) / 3 = 0.2
        assert abs(acc.get_average_loss() - 0.2) < 1e-10

    def test_get_all_predictions_concatenates(self):
        """Test get_all_predictions concatenates batches correctly."""
        acc = MetricsAccumulator()

        acc.add_batch(np.array([1.0, 2.0]), np.array([1.1, 2.1]), 0.1)
        acc.add_batch(np.array([3.0, 4.0]), np.array([3.2, 4.2]), 0.2)

        y_true, y_pred = acc.get_all_predictions()

        np.testing.assert_array_equal(y_true, np.array([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_array_equal(y_pred, np.array([1.1, 2.1, 3.2, 4.2]))

    def test_reset(self):
        """Test reset clears all data."""
        acc = MetricsAccumulator()

        acc.add_batch(np.array([1.0, 2.0]), np.array([1.1, 2.1]), 0.1)
        acc.add_batch(np.array([3.0, 4.0]), np.array([3.2, 4.2]), 0.2)

        assert len(acc) == 2

        acc.reset()

        assert len(acc) == 0
        assert len(acc.y_true_batches) == 0
        assert len(acc.y_pred_batches) == 0
        assert len(acc.losses) == 0

    def test_data_is_copied(self):
        """Test that add_batch copies data (doesn't keep references)."""
        acc = MetricsAccumulator()

        y_true = np.array([1.0, 2.0])
        y_pred = np.array([1.1, 2.1])

        acc.add_batch(y_true, y_pred, 0.1)

        # Modify original arrays
        y_true[0] = 999.0
        y_pred[0] = 999.0

        # Accumulated data should be unchanged
        stored_true, stored_pred = acc.get_all_predictions()
        assert stored_true[0] == 1.0
        assert stored_pred[0] == 1.1


class TestTrainingMetricsTracker:
    """Test suite for TrainingMetricsTracker."""

    def test_add_batch_delegates(self):
        """Test add_batch delegates to accumulator."""
        tracker = TrainingMetricsTracker()

        y_true = np.array([1.0, 2.0])
        y_pred = np.array([1.1, 2.1])
        tracker.add_batch(y_true, y_pred, 0.1)

        assert len(tracker.accumulator) == 1

    def test_get_epoch_summary_generic_metrics_only(self):
        """Verify Option 3: base class returns ONLY generic metrics."""
        tracker = TrainingMetricsTracker()

        tracker.add_batch(np.array([1.0, 2.0]), np.array([1.1, 2.1]), 0.1)
        tracker.add_batch(np.array([3.0, 4.0]), np.array([3.2, 4.2]), 0.2)

        summary = tracker.get_epoch_summary()

        # Should have ONLY generic metrics
        assert set(summary.keys()) == {'avg_loss', 'num_samples'}

        # Verify no regression metrics in base class
        assert 'mae' not in summary
        assert 'rmse' not in summary
        assert 'mse' not in summary
        assert 'max_error' not in summary

        # Verify values
        assert abs(summary['avg_loss'] - 0.15) < 1e-10  # (0.1 + 0.2) / 2
        assert summary['num_samples'] == 4  # 2 + 2 samples

    def test_reset_epoch(self):
        """Test reset_epoch clears data."""
        tracker = TrainingMetricsTracker()

        tracker.add_batch(np.array([1.0, 2.0]), np.array([1.1, 2.1]), 0.1)
        assert len(tracker.accumulator) == 1

        tracker.reset_epoch()
        assert len(tracker.accumulator) == 0

    def test_get_all_predictions(self):
        """Test get_all_predictions returns accumulated data."""
        tracker = TrainingMetricsTracker()

        tracker.add_batch(np.array([1.0, 2.0]), np.array([1.1, 2.1]), 0.1)
        tracker.add_batch(np.array([3.0, 4.0]), np.array([3.2, 4.2]), 0.2)

        y_true, y_pred = tracker.get_all_predictions()

        np.testing.assert_array_equal(y_true, np.array([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_array_equal(y_pred, np.array([1.1, 2.1, 3.2, 4.2]))


class TestTestingMetricsTracker:
    """Test suite for TestingMetricsTracker."""

    def test_add_batch_delegates(self):
        """Test add_batch delegates to accumulator."""
        tracker = TestingMetricsTracker()

        y_true = np.array([1.0, 2.0])
        y_pred = np.array([1.1, 2.1])
        tracker.add_batch(y_true, y_pred, 0.1)

        assert len(tracker.accumulator) == 1

    def test_get_test_summary_generic_metrics_only(self):
        """Verify Option 3: base class returns ONLY generic metrics."""
        tracker = TestingMetricsTracker()

        tracker.add_batch(np.array([1.0, 2.0]), np.array([1.1, 2.1]), 0.1)
        tracker.add_batch(np.array([3.0, 4.0]), np.array([3.2, 4.2]), 0.2)

        summary = tracker.get_test_summary()

        # Should have ONLY generic metrics
        assert set(summary.keys()) == {'avg_loss', 'num_samples'}

        # Verify no regression metrics in base class
        assert 'mae' not in summary
        assert 'rmse' not in summary
        assert 'mse' not in summary
        assert 'max_error' not in summary

        # Verify values
        assert abs(summary['avg_loss'] - 0.15) < 1e-10  # (0.1 + 0.2) / 2
        assert summary['num_samples'] == 4  # 2 + 2 samples

    def test_get_all_predictions(self):
        """Test get_all_predictions returns accumulated data."""
        tracker = TestingMetricsTracker()

        tracker.add_batch(np.array([1.0, 2.0]), np.array([1.1, 2.1]), 0.1)
        tracker.add_batch(np.array([3.0, 4.0]), np.array([3.2, 4.2]), 0.2)

        y_true, y_pred = tracker.get_all_predictions()

        np.testing.assert_array_equal(y_true, np.array([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_array_equal(y_pred, np.array([1.1, 2.1, 3.2, 4.2]))
