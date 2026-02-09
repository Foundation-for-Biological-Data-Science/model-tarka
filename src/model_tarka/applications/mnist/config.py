"""Configuration for MNIST digit classification."""

from dataclasses import dataclass, field
from typing import Dict, Any
import torch
from model_tarka.workflow.config import get_default_device


@dataclass
class MNISTModelConfig:
    """Configuration for MNIST classification model and training."""

    # Architecture
    hidden_units_1: int = 128
    hidden_units_2: int = 64
    dropout_rate: float = 0.2

    # Data
    num_classes: int = 10
    data_dir: str = "./data"

    # Training
    n_epochs: int = 10
    learning_rate: float = 0.001
    batch_size: int = 64
    device: torch.device = field(default_factory=get_default_device)

    # Display names for MLflow logging
    _display_names: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        """Set up display names for MLflow parameters."""
        if not self._display_names:
            self._display_names = {
                'hidden_units_1': 'Hidden Units - Layer 1',
                'hidden_units_2': 'Hidden Units - Layer 2',
                'dropout_rate': 'Dropout Rate',
                'num_classes': 'Number of Classes',
                'n_epochs': 'Number of Epochs',
                'learning_rate': 'Learning Rate',
                'batch_size': 'Batch Size',
                'device': 'Device',
            }

    def log_to_context(self, context):
        """Log configuration parameters to MLflow context.

        Args:
            context: ExperimentContext instance
        """
        params_dict = self.to_dict()
        for key, value in params_dict.items():
            display_name = self._display_names.get(key, key)
            context.log_param(display_name, value)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization.

        Returns:
            Dictionary of config parameters (excluding _display_names)
        """
        return {
            'hidden_units_1': self.hidden_units_1,
            'hidden_units_2': self.hidden_units_2,
            'dropout_rate': self.dropout_rate,
            'num_classes': self.num_classes,
            'data_dir': self.data_dir,
            'n_epochs': self.n_epochs,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'device': str(self.device),
        }
