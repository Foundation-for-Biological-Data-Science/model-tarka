# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
"""
Configuration for sine wave fitting experiments.

Centralizes hyperparameters with auto-logging support for ExperimentContext.
"""

from dataclasses import dataclass, field
from typing import Dict, Any
import torch
from model_tarka.workflow.config import log_dataclass_to_context, get_default_device


@dataclass
class SineModelConfig:
    """
    Hyperparameters for sine wave fitting model.

    Fields:
        Model architecture:
        - hidden_units: Number of hidden layer neurons
        - activation: Activation function name

        Data:
        - n_train_samples: Number of training samples
        - n_test_samples: Number of test samples

        Training:
        - n_epochs: Number of training epochs
        - learning_rate: Optimizer learning rate
        - batch_size: Training batch size
        - device: PyTorch device for model and data
    """

    # Model architecture
    hidden_units: int = 20
    activation: str = 'relu'

    # Data
    n_train_samples: int = 500
    n_test_samples: int = 200

    # Training
    n_epochs: int = 2000
    learning_rate: float = 0.001
    batch_size: int = 32
    device: torch.device = field(default_factory=get_default_device)

    # Display names for MLflow UI (private field, not logged)
    _display_names: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        """Initialize display names mapping for human-readable MLflow UI."""
        if not self._display_names:
            self._display_names = {
                'hidden_units': 'Hidden Units',
                'learning_rate': 'Learning Rate',
                'batch_size': 'Batch Size',
                'n_epochs': 'Epochs',
                'n_train_samples': 'Training Samples',
                'n_test_samples': 'Test Samples',
                'activation': 'Activation Function',
                'device': 'Device',
            }

    def log_to_context(self, context: Any) -> None:
        """
        Log all configuration parameters to ExperimentContext.

        Args:
            context: ExperimentContext instance

        Example:
            >>> config = SineModelConfig(learning_rate=0.01)
            >>> config.log_to_context(context)
            # Logs all parameters with display names to MLflow
        """
        log_dataclass_to_context(self, context, self._display_names)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.

        Returns:
            Dictionary of all public configuration fields
        """
        return {
            'hidden_units': self.hidden_units,
            'activation': self.activation,
            'n_train_samples': self.n_train_samples,
            'n_test_samples': self.n_test_samples,
            'n_epochs': self.n_epochs,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'device': str(self.device),
        }
