# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
"""
ExperimentContext: Unified MLflow lifecycle and environment management.

This module provides a no-op pattern for experiment tracking that eliminates
conditional checks throughout training code. When enable_mlflow=False, all
methods are silent no-ops.
"""

import sys
from typing import Optional, Dict, Any
import mlflow 
import mlflow.pytorch as mtch
import matplotlib


class ExperimentContext:
    """
    Manages MLflow experiment lifecycle and environment configuration.

    Implements no-op pattern: all methods check enable_mlflow internally,
    eliminating the need for conditional checks in calling code.

    Features:
    - IPython environment detection
    - Automatic matplotlib backend configuration
    - Unified MLflow run lifecycle management
    - Graceful no-op mode when MLflow disabled

    Example:
        >>> context = ExperimentContext("my_experiment", enable_mlflow=True)
        >>> context.start_run()
        >>> context.log_param("learning_rate", 0.001)
        >>> # ... training code ...
        >>> context.log_metric("loss", loss_value, step=epoch)
        >>> context.end_run()
    """

    def __init__(
        self,
        experiment_name: str,
        tracking_uri: str = "file:./mlruns",
        enable_mlflow: bool = True,
        auto_configure_backend: bool = True
    ):
        """
        Initialize experiment context.

        Args:
            experiment_name: Name of the MLflow experiment
            tracking_uri: MLflow tracking URI (default: local file storage)
            enable_mlflow: If False, all methods become no-ops
            auto_configure_backend: If True, set matplotlib to 'Agg' when MLflow enabled
        """
        self._experiment_name = experiment_name
        self._tracking_uri = tracking_uri
        self._enable_mlflow = enable_mlflow
        self._run_active = False

        # Detect IPython environment
        self._is_ipython = hasattr(sys, 'ps1') or 'IPython' in sys.modules

        # Configure matplotlib backend before any pyplot imports
        if auto_configure_backend and enable_mlflow:
            matplotlib.use('Agg')  # Non-interactive backend

        # Initialize MLflow if enabled
        if self._enable_mlflow:
            # End any existing run (useful for IPython re-runs)
            if mlflow.active_run():
                mlflow.end_run()

            mlflow.set_tracking_uri(self._tracking_uri)
            mlflow.set_experiment(self._experiment_name)

    @property
    def is_ipython(self) -> bool:
        """True if running in IPython environment."""
        return self._is_ipython

    def start_run(self, run_name: Optional[str] = None) -> 'ExperimentContext':
        """
        Start a new MLflow run.

        Args:
            run_name: Optional name for the run

        Returns:
            Self for method chaining
        """
        if self._enable_mlflow:
            mlflow.start_run(run_name=run_name)
            self._run_active = True
        return self

    def end_run(self) -> None:
        """End the current MLflow run."""
        if self._enable_mlflow and self._run_active:
            mlflow.end_run()
            self._run_active = False

    def log_param(self, key: str, value: Any) -> None:
        """Log a single parameter (no-op if MLflow disabled)."""
        if self._enable_mlflow:
            mlflow.log_param(key, value)

    def log_params(self, params: Dict[str, Any]) -> None:
        """Log multiple parameters (no-op if MLflow disabled)."""
        if self._enable_mlflow:
            mlflow.log_params(params)

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a single metric (no-op if MLflow disabled)."""
        if self._enable_mlflow:
            mlflow.log_metric(key, value, step=step)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log multiple metrics (no-op if MLflow disabled)."""
        if self._enable_mlflow:
            mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: str) -> None:
        """Log an artifact file (no-op if MLflow disabled)."""
        if self._enable_mlflow:
            mlflow.log_artifact(local_path)

    def log_model(self, model: Any, name: str, **kwargs) -> None:
        """
        Log a model artifact (no-op if MLflow disabled).

        Args:
            model: Model object to log
            name: Name for the model artifact (artifact_path in older API)
            **kwargs: Additional arguments passed to framework-specific log_model
        """
        if self._enable_mlflow:
            # Detect PyTorch models
            import torch
            if isinstance(model, torch.nn.Module):
                import mlflow.pytorch
                mtch.log_model(
                    pytorch_model=model,
                    name=name,
                    **kwargs
                )

    def get_run_id(self) -> Optional[str]:
        """
        Get the current run ID.

        Returns:
            Run ID string if run is active, None otherwise
        """
        if self._enable_mlflow and self._run_active:
            run = mlflow.active_run()
            if run:
                return run.info.run_id
        return None

    def __enter__(self) -> 'ExperimentContext':
        """Context manager entry: start run."""
        return self.start_run()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit: end run."""
        self.end_run()
