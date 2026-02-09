# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
"""
Configuration utilities for experiment tracking.

Provides helper functions and protocols for auto-logging dataclass configs
to ExperimentContext using reflection.
"""

from typing import Protocol, Dict, Any, Optional
from dataclasses import fields, is_dataclass
import torch


# ============================================================================
# Device Configuration
# ============================================================================

# Preferred GPU backend for auto-detection: 'cuda' for NVIDIA GPUs, 'mps' for Apple Silicon
# Users can modify this constant to match their hardware preference
PREFERRED_GPU_BACKEND = 'cuda'  # Change to 'mps' for Mac with Apple Silicon


def get_default_device() -> torch.device:
    """
    Get default PyTorch device based on hardware availability and preference.

    Checks device availability in this order:
    1. Preferred GPU backend (MPS or CUDA) if available
    2. CUDA if available (fallback when MPS is preferred but unavailable)
    3. CPU as final fallback

    Returns:
        torch.device: Best available device

    Example:
        >>> # For Mac users, set PREFERRED_GPU_BACKEND = 'mps' at module level
        >>> device = get_default_device()
        >>> print(device)  # mps, cuda, or cpu
    """
    if PREFERRED_GPU_BACKEND == 'mps' and torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


class ExperimentConfig(Protocol):
    """
    Protocol for experiment configurations.

    Implementations should typically be dataclasses that define:
    - Hyperparameters as fields
    - Optional display name mapping for MLflow UI
    - log_to_context() method for automatic logging
    """

    def log_to_context(self, context: Any) -> None:
        """Log configuration to ExperimentContext."""
        ...

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        ...


def log_dataclass_to_context(
    config: Any,
    context: Any,
    display_names: Optional[Dict[str, str]] = None
) -> None:
    """
    Log all fields from a dataclass to ExperimentContext.

    Uses reflection to extract all public fields (not starting with '_')
    from a dataclass and logs them as parameters.

    Args:
        config: Dataclass instance to log
        context: ExperimentContext instance
        display_names: Optional mapping from field names to display names
                      for human-readable MLflow UI

    Example:
        >>> @dataclass
        ... class Config:
        ...     learning_rate: float = 0.001
        ...     batch_size: int = 32
        ...     _internal: str = "skip"
        >>>
        >>> config = Config()
        >>> log_dataclass_to_context(
        ...     config,
        ...     context,
        ...     display_names={'learning_rate': 'Learning Rate'}
        ... )
        # Logs: 'Learning Rate' = 0.001, 'batch_size' = 32
        # Skips: '_internal' (private field)
    """
    if not is_dataclass(config):
        raise TypeError(f"Expected dataclass, got {type(config)}")

    display_names = display_names or {}

    for field in fields(config):
        # Skip private fields (starting with underscore)
        if field.name.startswith('_'):
            continue

        value = getattr(config, field.name)

        # Use display name if provided, otherwise use field name
        param_name = display_names.get(field.name, field.name)

        context.log_param(param_name, value)
