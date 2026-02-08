# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
"""Tests for sine-specific metric trackers."""

import numpy as np
from model_tarka.applications.sine_metrics import (
    SineTrainingMetricsTracker,
    SineTestingMetricsTracker
)


class TestSineTrainingMetricsTracker:
    """Test suite for SineTrainingMetricsTracker."""

    def test_add_batch_accepts_x_parameter(self):
        """Test that add_batch accepts and stores x values."""
        tracker = SineTrainingMetricsTracker()

        x = np.array([0.0, 0.5, 1.0])
        y_true = np.array([0.0, 0.479, 0.841])
        y_pred = np.array([0.05, 0.5, 0.85])

        tracker.add_batch(x, y_true, y_pred, 0.01)

        assert len(tracker.x_batches) == 1
        np.testing.assert_array_equal(tracker.x_batches[0], x)

    def test_get_epoch_summary_includes_regression_metrics(self):
        """Verify Option 3: sine tracker ADDS regression metrics."""
        tracker = SineTrainingMetricsTracker()

        x = np.array([0.0, 1.0])
        y_true = np.array([1.0, 2.0])
        y_pred = np.array([1.1, 2.1])

        tracker.add_batch(x, y_true, y_pred, 0.1)

        summary = tracker.get_epoch_summary()

        # Should have generic + regression metrics
        expected_keys = {'avg_loss', 'num_samples', 'mae', 'rmse', 'mse', 'max_error'}
        assert set(summary.keys()) == expected_keys

        # Verify regression metrics are computed correctly
        assert abs(summary['mae'] - 0.1) < 1e-10  # Known value
        assert abs(summary['mse'] - 0.01) < 1e-10  # (0.1^2 + 0.1^2) / 2
        assert abs(summary['rmse'] - 0.1) < 1e-10  # sqrt(0.01)
        assert abs(summary['max_error'] - 0.1) < 1e-10

    def test_get_visualization_data(self):
        """Test get_visualization_data returns correct structure."""
        tracker = SineTrainingMetricsTracker()

        x = np.array([0.0, 0.5, 1.0])
        y_true = np.array([0.0, 0.479, 0.841])
        y_pred = np.array([0.05, 0.5, 0.85])

        tracker.add_batch(x, y_true, y_pred, 0.01)

        viz_data = tracker.get_visualization_data()

        # Check structure
        assert 'x' in viz_data
        assert 'y_true' in viz_data
        assert 'y_pred' in viz_data
        assert 'residuals' in viz_data

        # Check values
        np.testing.assert_array_equal(viz_data['x'], x)
        np.testing.assert_array_equal(viz_data['y_true'], y_true)
        np.testing.assert_array_equal(viz_data['y_pred'], y_pred)

        # Check residuals computation
        expected_residuals = y_true - y_pred
        np.testing.assert_array_almost_equal(viz_data['residuals'], expected_residuals)

    def test_multiple_batches_concatenate(self):
        """Test that multiple batches accumulate correctly."""
        tracker = SineTrainingMetricsTracker()

        # Batch 1
        tracker.add_batch(
            np.array([0.0, 0.5]),
            np.array([0.0, 0.479]),
            np.array([0.05, 0.5]),
            0.01
        )

        # Batch 2
        tracker.add_batch(
            np.array([1.0, 1.5]),
            np.array([0.841, 0.997]),
            np.array([0.85, 1.0]),
            0.02
        )

        viz_data = tracker.get_visualization_data()

        # Check all batches are concatenated
        assert len(viz_data['x']) == 4
        assert len(viz_data['y_true']) == 4
        assert len(viz_data['y_pred']) == 4
        assert len(viz_data['residuals']) == 4

        # Check order is preserved
        expected_x = np.array([0.0, 0.5, 1.0, 1.5])
        np.testing.assert_array_equal(viz_data['x'], expected_x)

    def test_get_random_example_sampling(self):
        """Test get_random_example returns sub-sampled data."""
        tracker = SineTrainingMetricsTracker()

        # Add 100 points
        x = np.linspace(0, 2, 100)
        y_true = np.sin(x * np.pi)
        y_pred = y_true + np.random.randn(100) * 0.01

        tracker.add_batch(x, y_true, y_pred, 0.01)

        # Request 20 random samples
        sample = tracker.get_random_example(n=20)

        assert len(sample['x']) == 20
        assert len(sample['y_true']) == 20
        assert len(sample['y_pred']) == 20
        assert len(sample['residuals']) == 20

    def test_get_random_example_respects_max(self):
        """Test get_random_example doesn't exceed available points."""
        tracker = SineTrainingMetricsTracker()

        # Add only 5 points
        x = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
        y_true = np.array([0.0, 0.479, 0.841, 0.997, 0.909])
        y_pred = y_true + 0.01

        tracker.add_batch(x, y_true, y_pred, 0.01)

        # Request 100 samples (more than available)
        sample = tracker.get_random_example(n=100)

        # Should only return 5 (all available)
        assert len(sample['x']) == 5

    def test_reset_epoch_clears_all_data(self):
        """Test reset_epoch clears both base and sine-specific data."""
        tracker = SineTrainingMetricsTracker()

        tracker.add_batch(
            np.array([0.0, 0.5]),
            np.array([0.0, 0.479]),
            np.array([0.05, 0.5]),
            0.01
        )

        assert len(tracker.x_batches) == 1
        assert len(tracker.accumulator) == 1

        tracker.reset_epoch()

        assert len(tracker.x_batches) == 0
        assert len(tracker.accumulator) == 0

    def test_x_data_is_copied(self):
        """Test that x data is copied, not referenced."""
        tracker = SineTrainingMetricsTracker()

        x = np.array([0.0, 0.5, 1.0])
        y_true = np.array([0.0, 0.479, 0.841])
        y_pred = np.array([0.05, 0.5, 0.85])

        tracker.add_batch(x, y_true, y_pred, 0.01)

        # Modify original x
        x[0] = 999.0

        # Stored x should be unchanged
        viz_data = tracker.get_visualization_data()
        assert viz_data['x'][0] == 0.0


class TestSineTestingMetricsTracker:
    """Test suite for SineTestingMetricsTracker."""

    def test_method_exists(self):
        """Verify method is correctly named get_test_summary (post-bugfix)."""
        tracker = SineTestingMetricsTracker()

        assert hasattr(tracker, 'get_test_summary')
        assert callable(tracker.get_test_summary)

    def test_add_batch_accepts_x_parameter(self):
        """Test that add_batch accepts and stores x values."""
        tracker = SineTestingMetricsTracker()

        x = np.array([0.0, 0.5, 1.0])
        y_true = np.array([0.0, 0.479, 0.841])
        y_pred = np.array([0.05, 0.5, 0.85])

        tracker.add_batch(x, y_true, y_pred, 0.01)

        assert len(tracker.x_batches) == 1
        np.testing.assert_array_equal(tracker.x_batches[0], x)

    def test_get_test_summary_includes_regression_metrics(self):
        """Verify Option 3: sine tracker ADDS regression metrics."""
        tracker = SineTestingMetricsTracker()

        x = np.array([0.0, 1.0])
        y_true = np.array([1.0, 2.0])
        y_pred = np.array([1.1, 2.1])

        tracker.add_batch(x, y_true, y_pred, 0.1)

        summary = tracker.get_test_summary()

        # Should have generic + regression metrics
        expected_keys = {'avg_loss', 'num_samples', 'mae', 'rmse', 'mse', 'max_error'}
        assert set(summary.keys()) == expected_keys

        # Verify regression metrics are computed correctly
        assert abs(summary['mae'] - 0.1) < 1e-10
        assert abs(summary['mse'] - 0.01) < 1e-10
        assert abs(summary['rmse'] - 0.1) < 1e-10
        assert abs(summary['max_error'] - 0.1) < 1e-10

    def test_get_visualization_data(self):
        """Test get_visualization_data returns correct structure."""
        tracker = SineTestingMetricsTracker()

        x = np.array([0.0, 0.5, 1.0])
        y_true = np.array([0.0, 0.479, 0.841])
        y_pred = np.array([0.05, 0.5, 0.85])

        tracker.add_batch(x, y_true, y_pred, 0.01)

        viz_data = tracker.get_visualization_data()

        # Check structure
        assert 'x' in viz_data
        assert 'y_true' in viz_data
        assert 'y_pred' in viz_data
        assert 'residuals' in viz_data

        # Check values
        np.testing.assert_array_equal(viz_data['x'], x)
        np.testing.assert_array_equal(viz_data['y_true'], y_true)
        np.testing.assert_array_equal(viz_data['y_pred'], y_pred)

        expected_residuals = y_true - y_pred
        np.testing.assert_array_almost_equal(viz_data['residuals'], expected_residuals)

    def test_multiple_batches_concatenate(self):
        """Test that multiple batches accumulate correctly."""
        tracker = SineTestingMetricsTracker()

        # Batch 1
        tracker.add_batch(
            np.array([0.0, 0.5]),
            np.array([0.0, 0.479]),
            np.array([0.05, 0.5]),
            0.01
        )

        # Batch 2
        tracker.add_batch(
            np.array([1.0, 1.5]),
            np.array([0.841, 0.997]),
            np.array([0.85, 1.0]),
            0.02
        )

        viz_data = tracker.get_visualization_data()

        # Check all batches are concatenated
        assert len(viz_data['x']) == 4
        assert len(viz_data['y_true']) == 4
        assert len(viz_data['y_pred']) == 4
        assert len(viz_data['residuals']) == 4

    def test_get_random_example_sampling(self):
        """Test get_random_example returns sub-sampled data."""
        tracker = SineTestingMetricsTracker()

        # Add 100 points
        x = np.linspace(0, 2, 100)
        y_true = np.sin(x * np.pi)
        y_pred = y_true + np.random.randn(100) * 0.01

        tracker.add_batch(x, y_true, y_pred, 0.01)

        # Request 20 random samples
        sample = tracker.get_random_example(n=20)

        assert len(sample['x']) == 20
        assert len(sample['y_true']) == 20
        assert len(sample['y_pred']) == 20
        assert len(sample['residuals']) == 20
