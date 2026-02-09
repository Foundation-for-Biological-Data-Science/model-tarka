# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
"""
Workflow utilities for experiment tracking and execution modes.

This module provides minimal abstractions for MLflow experiment management,
configuration logging, and runtime mode support (train-only, test-only, full).

Key components:
- ExperimentContext: No-op pattern for MLflow lifecycle management
- RuntimeMode: Support for train-only, test-only, and full workflows
- Configuration helpers: Auto-log dataclass configs to MLflow

Example:
    >>> from model_tarka.workflow import ExperimentContext, RuntimeMode
    >>> from model_tarka.applications.sine_config import SineModelConfig
    >>>
    >>> context = ExperimentContext("experiment", enable_mlflow=True)
    >>> context.start_run()
    >>>
    >>> config = SineModelConfig()
    >>> config.log_to_context(context)
    >>>
    >>> # ... training code ...
    >>> context.log_metric("loss", loss_value, step=epoch)
    >>> context.end_run()
"""

from .context import ExperimentContext
from .modes import RuntimeMode, checkpoint_model, load_model_from_checkpoint
from .config import (
    ExperimentConfig,
    log_dataclass_to_context,
    get_default_device,
    PREFERRED_GPU_BACKEND
)
from .runner import SupervisedWorkflowRunner

__all__ = [
    'ExperimentContext',
    'RuntimeMode',
    'checkpoint_model',
    'load_model_from_checkpoint',
    'ExperimentConfig',
    'log_dataclass_to_context',
    'get_default_device',
    'PREFERRED_GPU_BACKEND',
    'SupervisedWorkflowRunner',
]
