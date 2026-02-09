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

        # Clean up any stale MLflow state from previous runs (important for IPython)
        self._cleanup_mlflow_state()

        # Configure matplotlib backend before any pyplot imports
        if auto_configure_backend:
            self._configure_matplotlib_backend(enable_mlflow)

        # Initialize MLflow if enabled
        if self._enable_mlflow:
            mlflow.set_tracking_uri(self._tracking_uri)
            mlflow.set_experiment(self._experiment_name)

    def _is_ipython_session(self) -> bool:
        """Check if running in IPython environment."""
        return self._is_ipython

    def _cleanup_mlflow_state(self) -> None:
        """Clean up global MLflow state from previous runs.

        In IPython sessions, MLflow module state persists across %run invocations.
        This ensures we start with a clean slate even when enable_mlflow=False.
        """
        # End any active runs from previous script invocations
        try:
            while mlflow.active_run():
                mlflow.end_run()
        except Exception:
            # If MLflow has issues, don't crash - just continue
            pass

    def _configure_matplotlib_backend(self, enable_mlflow: bool) -> None:
        """Configure matplotlib backend with IPython-aware cleanup.

        In IPython sessions, matplotlib backend cannot be changed after first
        initialization. We clear the figure cache and avoid redundant backend
        switching to minimize issues with successive %run invocations.
        """
        import matplotlib.pyplot as plt

        # Close all existing figures to prevent memory accumulation
        plt.close('all')

        # Determine desired backend
        desired_backend = 'Agg' if enable_mlflow else None

        if desired_backend:
            current_backend = matplotlib.get_backend()

            # Only call use() if backend isn't already set correctly
            # This avoids warnings in IPython when backend is already initialized
            if current_backend.lower() != desired_backend.lower():
                # Try to switch, but this may not work in IPython after first run
                try:
                    matplotlib.use(desired_backend)
                except Exception:
                    # Backend already set, can't change it
                    # In IPython, this is expected on successive runs
                    if self._is_ipython_session():
                        # Log debug info but don't error - it's expected
                        pass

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

    def start_nested_run(
        self,
        parent_run_id: str,
        run_name: Optional[str] = None
    ) -> 'ExperimentContext':
        """
        Start a nested MLflow run as a child of an existing run.

        Args:
            parent_run_id: Run ID of the parent run
            run_name: Optional name for the nested run

        Returns:
            Self for method chaining

        Example:
            >>> context = ExperimentContext("experiment", enable_mlflow=True)
            >>> context.start_nested_run(
            ...     parent_run_id="abc123",
            ...     run_name="test_abc123"
            ... )
            >>> context.log_metric("test_loss", 0.05)
            >>> context.end_run()
        """
        if self._enable_mlflow:
            from mlflow.tracking import MlflowClient

            # Get parent run's experiment to ensure child is in same experiment
            client = MlflowClient()
            parent_run = client.get_run(parent_run_id)
            experiment_id = parent_run.info.experiment_id

            # Start nested run with explicit parent relationship
            mlflow.start_run(
                run_name=run_name,
                experiment_id=experiment_id,
                nested=True,
                tags={"mlflow.parentRunId": parent_run_id}
            )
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
