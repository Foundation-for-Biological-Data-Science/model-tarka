# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
"""Tests for pure regression metric functions."""

import numpy as np
from model_tarka.metric_helpers.regression_metrics import (
    compute_mae,
    compute_rmse,
    compute_mse,
    compute_max_error
)


def test_perfect_predictions():
    """Test all metrics return 0 for perfect predictions."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])

    assert compute_mae(y_true, y_pred) == 0.0
    assert compute_rmse(y_true, y_pred) == 0.0
    assert compute_mse(y_true, y_pred) == 0.0
    assert compute_max_error(y_true, y_pred) == 0.0


def test_mae_known_values():
    """Test MAE with manually computed values."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.5, 2.5, 2.5])

    # MAE = (|1.0-1.5| + |2.0-2.5| + |3.0-2.5|) / 3
    #     = (0.5 + 0.5 + 0.5) / 3 = 0.5
    expected = 0.5
    result = compute_mae(y_true, y_pred)

    assert abs(result - expected) < 1e-10


def test_mse_known_values():
    """Test MSE with manually computed values."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 3.0, 2.0])

    # MSE = ((1-1)^2 + (2-3)^2 + (3-2)^2) / 3
    #     = (0 + 1 + 1) / 3 = 2/3
    expected = 2.0 / 3.0
    result = compute_mse(y_true, y_pred)

    assert abs(result - expected) < 1e-10


def test_rmse_known_values():
    """Test RMSE with manually computed values."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 3.0, 2.0])

    # RMSE = sqrt(MSE) = sqrt(2/3)
    expected = np.sqrt(2.0 / 3.0)
    result = compute_rmse(y_true, y_pred)

    assert abs(result - expected) < 1e-10


def test_max_error_known_values():
    """Test max error with manually computed values."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 2.5, 2.8])

    # Max error = max(|1.0-1.1|, |2.0-2.5|, |3.0-2.8|)
    #           = max(0.1, 0.5, 0.2) = 0.5
    expected = 0.5
    result = compute_max_error(y_true, y_pred)

    assert abs(result - expected) < 1e-10


def test_single_value():
    """Test metrics work with single value."""
    y_true = np.array([2.0])
    y_pred = np.array([2.5])

    assert compute_mae(y_true, y_pred) == 0.5
    assert compute_mse(y_true, y_pred) == 0.25
    assert abs(compute_rmse(y_true, y_pred) - 0.5) < 1e-10
    assert compute_max_error(y_true, y_pred) == 0.5


def test_negative_values():
    """Test metrics work with negative values."""
    y_true = np.array([-1.0, -2.0, -3.0])
    y_pred = np.array([-1.5, -2.5, -2.5])

    # MAE = (0.5 + 0.5 + 0.5) / 3 = 0.5
    assert abs(compute_mae(y_true, y_pred) - 0.5) < 1e-10

    # MSE = (0.25 + 0.25 + 0.25) / 3 = 0.25
    assert abs(compute_mse(y_true, y_pred) - 0.25) < 1e-10


def test_return_types():
    """Verify all functions return Python float, not np.float64."""
    y_true = np.array([1.0, 2.0])
    y_pred = np.array([1.1, 2.1])

    assert isinstance(compute_mae(y_true, y_pred), float)
    assert isinstance(compute_rmse(y_true, y_pred), float)
    assert isinstance(compute_mse(y_true, y_pred), float)
    assert isinstance(compute_max_error(y_true, y_pred), float)

    # Verify it's not np.float64
    assert type(compute_mae(y_true, y_pred)) is float
    assert type(compute_rmse(y_true, y_pred)) is float
    assert type(compute_mse(y_true, y_pred)) is float
    assert type(compute_max_error(y_true, y_pred)) is float


def test_symmetric_errors():
    """Test that positive and negative errors are treated equally."""
    # Two arrays with same absolute errors but different signs
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred_pos = np.array([1.5, 2.5, 3.5])  # All +0.5 error
    y_pred_neg = np.array([0.5, 1.5, 2.5])  # All -0.5 error

    # MAE, MSE, RMSE should be identical
    assert compute_mae(y_true, y_pred_pos) == compute_mae(y_true, y_pred_neg)
    assert compute_mse(y_true, y_pred_pos) == compute_mse(y_true, y_pred_neg)
    assert compute_rmse(y_true, y_pred_pos) == compute_rmse(y_true, y_pred_neg)
    assert compute_max_error(y_true, y_pred_pos) == compute_max_error(y_true, y_pred_neg)
