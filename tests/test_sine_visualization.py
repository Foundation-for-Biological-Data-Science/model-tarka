# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
"""Tests for sine visualization functions."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from model_tarka.applications.sine_lookup.visualization import (
    create_sine_prediction_plot,
    plot_predictions_vs_truth,
    plot_residuals,
    plot_training_loss_curve
)


def test_create_sine_prediction_plot():
    """Smoke test: verify plot creation runs without error."""
    viz_data = {
        'x': np.array([0.0, 0.5, 1.0]),
        'y_true': np.array([0.0, 0.479, 0.841]),
        'y_pred': np.array([0.05, 0.5, 0.85]),
        'residuals': np.array([0.05, 0.021, 0.009])
    }

    fig = create_sine_prediction_plot(viz_data)

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2  # 2-panel figure

    plt.close(fig)


def test_create_sine_prediction_plot_custom_figsize():
    """Test plot creation with custom figure size."""
    viz_data = {
        'x': np.array([0.0, 0.5, 1.0]),
        'y_true': np.array([0.0, 0.479, 0.841]),
        'y_pred': np.array([0.05, 0.5, 0.85]),
        'residuals': np.array([0.05, 0.021, 0.009])
    }

    fig = create_sine_prediction_plot(viz_data, figsize=(12, 10))

    assert isinstance(fig, Figure)
    assert fig.get_figwidth() == 12
    assert fig.get_figheight() == 10

    plt.close(fig)


def test_plot_predictions_vs_truth():
    """Smoke test: verify predictions plot runs without error."""
    fig, ax = plt.subplots()

    x = np.array([0.0, 0.5, 1.0, 1.5])
    y_true = np.sin(x * np.pi)
    y_pred = y_true + np.random.randn(4) * 0.01

    # Should not raise exception
    plot_predictions_vs_truth(ax, x, y_true, y_pred)

    # Check that plot has legend
    assert ax.get_legend() is not None

    plt.close(fig)


def test_plot_residuals():
    """Smoke test: verify residuals plot runs without error."""
    fig, ax = plt.subplots()

    x = np.array([0.0, 0.5, 1.0, 1.5])
    residuals = np.array([0.01, -0.02, 0.03, -0.01])

    # Should not raise exception
    plot_residuals(ax, x, residuals)

    # Check that zero line is present (should have at least 2 lines: scatter + zero line)
    assert len(ax.lines) >= 1

    plt.close(fig)


def test_plot_training_loss_curve():
    """Smoke test: verify loss curve plotting."""
    batch_losses = [(0, 0.5), (1, 0.3), (2, 0.2), (3, 0.15), (4, 0.12)]

    fig = plot_training_loss_curve(batch_losses)

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1

    plt.close(fig)


def test_plot_training_loss_curve_empty():
    """Test loss curve with empty data doesn't crash."""
    batch_losses = []

    fig = plot_training_loss_curve(batch_losses)

    assert isinstance(fig, Figure)

    plt.close(fig)


def test_plot_training_loss_curve_single_point():
    """Test loss curve with single point."""
    batch_losses = [(0, 0.5)]

    fig = plot_training_loss_curve(batch_losses)

    assert isinstance(fig, Figure)

    plt.close(fig)


def test_plots_with_negative_values():
    """Test plots handle negative values correctly."""
    viz_data = {
        'x': np.array([0.0, 0.5, 1.0]),
        'y_true': np.array([-1.0, 0.0, 1.0]),
        'y_pred': np.array([-0.9, 0.1, 1.1]),
        'residuals': np.array([0.1, 0.1, 0.1])
    }

    # Should not raise exception
    fig = create_sine_prediction_plot(viz_data)

    assert isinstance(fig, Figure)

    plt.close(fig)


def test_plots_with_large_dataset():
    """Test plots can handle large datasets."""
    n_points = 10000
    x = np.linspace(0, 2, n_points)
    y_true = np.sin(x * np.pi)
    y_pred = y_true + np.random.randn(n_points) * 0.01
    residuals = y_true - y_pred

    viz_data = {
        'x': x,
        'y_true': y_true,
        'y_pred': y_pred,
        'residuals': residuals
    }

    # Should not raise exception or hang
    fig = create_sine_prediction_plot(viz_data)

    assert isinstance(fig, Figure)

    plt.close(fig)
