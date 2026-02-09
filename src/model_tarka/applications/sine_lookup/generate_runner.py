# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

"""
Configure SupervisedWorkflowRunner for sine wave fitting application.

This module provides all creation functions and setup logic needed to
run the sine fitting workflow. Can be used directly from IPython or
via the sine_fitting.py script.

Example:
    >>> from model_tarka.applications.sine_lookup.generate_runner import setup_sine_workflow
    >>> from model_tarka.applications.sine_lookup.config import SineModelConfig
    >>> from model_tarka.workflow import RuntimeMode
    >>>
    >>> config = SineModelConfig(n_epochs=10)
    >>> runner = setup_sine_workflow(config, enable_mlflow=False)
    >>> runner.run(RuntimeMode.FULL)
"""

import torch
from model_tarka.workflow import SupervisedWorkflowRunner

# Import sine application components
from . import data as sdat
from . import model as smod
from . import metrics as sine_metrics
from . import visualization as sine_viz


# ============================================================================
# CREATION FUNCTIONS
# ============================================================================

def create_model(config):
    """Create the model for training/testing."""
    model = smod.SineModel(config)
    return model.to(config.device)


def create_train_data(config):
    """Create training dataset."""
    return sdat.SineData(config.n_train_samples)


def create_test_data(config):
    """Create test dataset."""
    return sdat.SineData(config.n_test_samples)


def create_loss_fn():
    """Create loss function."""
    return smod.sineLoss()


def create_optimizer(model, config):
    """Create optimizer for the model."""
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate)


def create_data_loader(dataset, config, shuffle=True):
    """Create data loader for batching."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        pin_memory=(config.device.type == "cuda")
    )


def create_train_tracker():
    """Create metrics tracker for training."""
    return sine_metrics.SineTrainingMetricsTracker()


def create_test_tracker():
    """Create metrics tracker for testing."""
    return sine_metrics.SineTestingMetricsTracker(sample_size=2)


def create_visualization(viz_data):
    """Create visualization figure from test results."""
    return sine_viz.create_sine_prediction_plot(viz_data, figsize=(5, 4))


def get_checkpoint_name(run_id):
    """Generate checkpoint name for this application."""
    return f"sine_model_{run_id[:8]}" if run_id else "sine_model"


# ============================================================================
# RUNNER SETUP
# ============================================================================

def setup_sine_workflow(config, enable_mlflow=True):
    """
    Configure and return a SupervisedWorkflowRunner for sine wave fitting.

    This function creates a runner with all necessary creation functions
    configured. The runner can then be used to execute training and testing
    workflows.

    Args:
        config: SineModelConfig instance with hyperparameters
        enable_mlflow: If True, enable MLflow logging

    Returns:
        Configured SupervisedWorkflowRunner ready to run

    Example:
        >>> config = SineModelConfig(n_epochs=10, learning_rate=0.01)
        >>> runner = setup_sine_workflow(config, enable_mlflow=True)
        >>> runner.run(RuntimeMode.FULL)
    """
    runner = SupervisedWorkflowRunner("sine_fitting", config, enable_mlflow)

    # Configure all creation functions
    runner.set_model_creator(create_model)
    runner.set_train_data_creator(create_train_data)
    runner.set_test_data_creator(create_test_data)
    runner.set_loss_fn_creator(create_loss_fn)
    runner.set_optimizer_creator(create_optimizer)
    runner.set_data_loader_creator(create_data_loader)
    runner.set_train_tracker_creator(create_train_tracker)
    runner.set_test_tracker_creator(create_test_tracker)
    runner.set_visualization_creator(create_visualization)
    runner.set_checkpoint_name_fn(get_checkpoint_name)

    return runner
