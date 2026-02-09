# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

"""
Sine wave fitting application.

This module provides all components for training a neural network to fit
a sine wave, including model architecture, data generation, metrics tracking,
visualization, and workflow configuration.

Quick start:
    >>> from model_tarka.applications.sine_lookup import setup_sine_workflow
    >>> from model_tarka.applications.sine_lookup.config import SineModelConfig
    >>> from model_tarka.workflow import RuntimeMode
    >>>
    >>> config = SineModelConfig(n_epochs=10)
    >>> runner = setup_sine_workflow(config, enable_mlflow=False)
    >>> runner.run(RuntimeMode.FULL)
"""

from .generate_runner import setup_sine_workflow

__all__ = ['setup_sine_workflow']