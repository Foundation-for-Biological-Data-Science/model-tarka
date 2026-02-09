# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

import sys
from typing import Any, Callable, Optional
from pathlib import Path

from .context import ExperimentContext
from .modes import RuntimeMode, checkpoint_model, load_model_from_checkpoint


class SupervisedWorkflowRunner:
    """
    Orchestrates training and testing workflows for regression/classification/fitting problems.

    This runner accepts creation functions for all workflow components (model, data,
    loss, optimizer, etc.) and executes the standard train/test workflow when run()
    is called.

    Design:
    - Accepts creation functions via setters (supports method chaining)
    - Validates all required functions are set before execution
    - Supports three runtime modes: FULL, TRAIN_ONLY, TEST_ONLY
    - Handles MLflow integration and checkpoint management

    Example:
        >>> from model_tarka.workflow import SupervisedWorkflowRunner, RuntimeMode
        >>> from model_tarka.applications.sine_lookup.config import SineModelConfig
        >>>
        >>> config = SineModelConfig()
        >>> runner = SupervisedWorkflowRunner("sine_fitting", config, enable_mlflow=True)
        >>>
        >>> # Configure creation functions
        >>> runner.set_model_creator(create_model)
        >>> runner.set_train_data_creator(create_train_data)
        >>> # ... set other creators ...
        >>>
        >>> # Run workflow
        >>> runner.run(RuntimeMode.FULL)
    """

    def __init__(
        self,
        experiment_name: str,
        config: Any,
        enable_mlflow: bool = True,
        tracking_uri: str = "file:./mlruns"
    ):
        """
        Initialize runner with experiment configuration.

        Args:
            experiment_name: Name of the MLflow experiment
            config: Configuration object (should have log_to_context method)
            enable_mlflow: If False, MLflow logging is disabled
            tracking_uri: MLflow tracking URI (default: local file storage)
        """
        self.experiment_name = experiment_name
        self.config = config
        self.enable_mlflow = enable_mlflow
        self.tracking_uri = tracking_uri

        # Creation functions (to be set by user via setters)
        self._create_model: Optional[Callable] = None
        self._create_train_data: Optional[Callable] = None
        self._create_test_data: Optional[Callable] = None
        self._create_loss_fn: Optional[Callable] = None
        self._create_optimizer: Optional[Callable] = None
        self._create_data_loader: Optional[Callable] = None
        self._create_train_tracker: Optional[Callable] = None
        self._create_test_tracker: Optional[Callable] = None
        self._create_visualization: Optional[Callable] = None
        self._get_checkpoint_name: Optional[Callable] = None

        # State for passing model between training and testing in FULL mode
        self._trained_model: Optional[Any] = None

    # Setters for creation functions (return self for method chaining)

    def set_model_creator(self, fn: Callable[[Any], Any]) -> 'SupervisedWorkflowRunner':
        """
        Set function that creates the model.

        Args:
            fn: Function with signature (config) -> model

        Returns:
            Self for method chaining
        """
        self._create_model = fn
        return self

    def set_train_data_creator(self, fn: Callable[[Any], Any]) -> 'SupervisedWorkflowRunner':
        """
        Set function that creates training dataset.

        Args:
            fn: Function with signature (config) -> dataset

        Returns:
            Self for method chaining
        """
        self._create_train_data = fn
        return self

    def set_test_data_creator(self, fn: Callable[[Any], Any]) -> 'SupervisedWorkflowRunner':
        """
        Set function that creates test dataset.

        Args:
            fn: Function with signature (config) -> dataset

        Returns:
            Self for method chaining
        """
        self._create_test_data = fn
        return self

    def set_loss_fn_creator(self, fn: Callable[[], Any]) -> 'SupervisedWorkflowRunner':
        """
        Set function that creates loss function.

        Args:
            fn: Function with signature () -> loss_fn

        Returns:
            Self for method chaining
        """
        self._create_loss_fn = fn
        return self

    def set_optimizer_creator(self, fn: Callable[[Any, Any], Any]) -> 'SupervisedWorkflowRunner':
        """
        Set function that creates optimizer.

        Args:
            fn: Function with signature (model, config) -> optimizer

        Returns:
            Self for method chaining
        """
        self._create_optimizer = fn
        return self

    def set_data_loader_creator(self, fn: Callable[[Any, Any, bool], Any]) -> 'SupervisedWorkflowRunner':
        """
        Set function that creates data loader.

        Args:
            fn: Function with signature (dataset, config, shuffle) -> DataLoader

        Returns:
            Self for method chaining
        """
        self._create_data_loader = fn
        return self

    def set_train_tracker_creator(self, fn: Callable[[], Any]) -> 'SupervisedWorkflowRunner':
        """
        Set function that creates training metrics tracker.

        Args:
            fn: Function with signature () -> tracker

        Returns:
            Self for method chaining
        """
        self._create_train_tracker = fn
        return self

    def set_test_tracker_creator(self, fn: Callable[[], Any]) -> 'SupervisedWorkflowRunner':
        """
        Set function that creates testing metrics tracker.

        Args:
            fn: Function with signature () -> tracker

        Returns:
            Self for method chaining
        """
        self._create_test_tracker = fn
        return self

    def set_visualization_creator(self, fn: Callable[[Any], Any]) -> 'SupervisedWorkflowRunner':
        """
        Set function that creates visualization figure.

        Args:
            fn: Function with signature (viz_data) -> figure

        Returns:
            Self for method chaining
        """
        self._create_visualization = fn
        return self

    def set_checkpoint_name_fn(self, fn: Callable[[Optional[str]], str]) -> 'SupervisedWorkflowRunner':
        """
        Set function that generates checkpoint names.

        Args:
            fn: Function with signature (run_id) -> str

        Returns:
            Self for method chaining
        """
        self._get_checkpoint_name = fn
        return self

    def _validate_setup(self) -> None:
        """
        Ensure all required creation functions have been set.

        Raises:
            ValueError: If any required creation function is missing
        """
        required = [
            ('_create_model', 'model creator'),
            ('_create_train_data', 'train data creator'),
            ('_create_test_data', 'test data creator'),
            ('_create_loss_fn', 'loss function creator'),
            ('_create_optimizer', 'optimizer creator'),
            ('_create_data_loader', 'data loader creator'),
            ('_create_train_tracker', 'train tracker creator'),
            ('_create_test_tracker', 'test tracker creator'),
            ('_create_visualization', 'visualization creator'),
            ('_get_checkpoint_name', 'checkpoint name function')
        ]
        missing = [display_name for attr_name, display_name in required
                   if getattr(self, attr_name) is None]
        if missing:
            raise ValueError(f"Missing creation functions: {', '.join(missing)}")

    def run(self, mode: RuntimeMode, run_id: Optional[str] = None) -> None:
        """
        Execute the workflow according to the specified mode.

        Args:
            mode: RuntimeMode (FULL, TRAIN_ONLY, or TEST_ONLY)
            run_id: MLflow run ID (required for TEST_ONLY mode)

        Raises:
            ValueError: If required creation functions are not set
            ValueError: If TEST_ONLY mode is used without run_id
        """
        # Validate all required creation functions are set
        self._validate_setup()

        if mode == RuntimeMode.TEST_ONLY and not run_id:
            raise ValueError("TEST_ONLY mode requires run_id parameter")

        # Initialize experiment context
        context = ExperimentContext(
            self.experiment_name,
            tracking_uri=self.tracking_uri,
            enable_mlflow=self.enable_mlflow
        )

        # Import matplotlib AFTER context init (backend configured)
        import matplotlib.pyplot as plt

        # Training block (if FULL or TRAIN_ONLY)
        if mode in (RuntimeMode.FULL, RuntimeMode.TRAIN_ONLY):
            self._run_training(context, mode)

        # Testing block (if FULL or TEST_ONLY)
        if mode in (RuntimeMode.FULL, RuntimeMode.TEST_ONLY):
            self._run_testing(context, mode, run_id, plt)

    def _run_training(self, context: ExperimentContext, mode: RuntimeMode) -> None:
        """
        Execute training loop.

        Args:
            context: ExperimentContext for logging
            mode: RuntimeMode (determines checkpoint behavior)
        """
        print("training")

        context.start_run()
        self.config.log_to_context(context)

        # Build training components
        model = self._create_model(self.config)  # type: ignore
        train_data = self._create_train_data(self.config)  # type: ignore
        loss_fn = self._create_loss_fn()  # type: ignore
        optimizer = self._create_optimizer(model, self.config)  # type: ignore
        batches = self._create_data_loader(train_data, self.config, shuffle=True)  # type: ignore
        train_tracker = self._create_train_tracker()  # type: ignore

        # Training loop
        device = getattr(self.config, 'device', None)
        for epoch in range(self.config.n_epochs):
            for x, y in batches:
                if device is not None:
                    x = x.to(device)
                    y = y.to(device)
                out = model(x)
                loss = loss_fn(out, y)
                train_tracker.add_batch(
                    x.cpu().numpy(), y.cpu().numpy(), out.detach().cpu().numpy(), loss.item()
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            epoch_metrics = train_tracker.get_epoch_summary()
            for metric_name, metric_value in epoch_metrics.items():
                context.log_metric(f"train_{metric_name}", metric_value, step=epoch)
            train_tracker.reset_epoch()

        print("\nTraining complete.")

        # Handle train-only mode
        if mode == RuntimeMode.TRAIN_ONLY:
            run_id = context.get_run_id()
            checkpoint_name = self._get_checkpoint_name(run_id)  # type: ignore
            checkpoint_model(context, model, checkpoint_name=checkpoint_name)
            print(f"Model checkpointed to run: {run_id}")
            context.end_run()
            print(f"To test this checkpoint, run with: --test-only --run-id {run_id}")
            sys.exit(0)

        # Store model for use in testing phase (FULL mode)
        self._trained_model = model

    def _run_testing(
        self,
        context: ExperimentContext,
        mode: RuntimeMode,
        run_id: Optional[str],
        plt: Any
    ) -> None:
        """
        Execute testing loop.

        Args:
            context: ExperimentContext for logging
            mode: RuntimeMode (determines model loading and checkpoint behavior)
            run_id: MLflow run ID (required for TEST_ONLY mode)
            plt: matplotlib.pyplot module
        """
        print("testing")

        if mode == RuntimeMode.TEST_ONLY:
            checkpoint_name = self._get_checkpoint_name(run_id)  # type: ignore
            model = load_model_from_checkpoint(run_id, checkpoint_name=checkpoint_name)  # type: ignore
            test_data = self._create_test_data(self.config)  # type: ignore
            loss_fn = self._create_loss_fn()  # type: ignore
            context.start_nested_run(
                parent_run_id=run_id,  # type: ignore
                run_name=f"test_{run_id[:8]}"  # type: ignore
            )
            self.config.log_to_context(context)
        else:
            # FULL mode - use trained model from training phase
            model = self._trained_model
            test_data = self._create_test_data(self.config)  # type: ignore
            loss_fn = self._create_loss_fn()  # type: ignore

        # Create test data loader
        test_batches = self._create_data_loader(test_data, self.config, shuffle=False)  # type: ignore
        test_tracker = self._create_test_tracker()  # type: ignore

        device = getattr(self.config, 'device', None)
        for x, y in test_batches:
            if device is not None:
                x = x.to(device)
                y = y.to(device)
            out = model(x) # pyright: ignore[reportOptionalCall]
            loss = loss_fn(out, y)
            test_tracker.add_batch(
                x.cpu().numpy(), y.cpu().numpy(), out.detach().cpu().numpy(), loss.item()
            )

        test_metrics = test_tracker.get_test_summary()
        for metric_name, metric_value in test_metrics.items():
            context.log_metric(f"test_{metric_name}", metric_value)

        if mode == RuntimeMode.FULL:
            run_id = context.get_run_id()
            checkpoint_name = self._get_checkpoint_name(run_id)  # type: ignore
            checkpoint_model(context, model, checkpoint_name=checkpoint_name)
            print(f"Model checkpointed to run: {run_id}")

        # Visualization
        viz_data = test_tracker.get_sampled_data()
        fig = self._create_visualization(viz_data)  # type: ignore

        if self.enable_mlflow:
            fig_path = Path("test_predictions.png")
            fig.savefig(fig_path.name, dpi=150, bbox_inches='tight')
            plt.close(fig)
            context.log_artifact(fig_path.name)
            fig_path.unlink()
            context.end_run()
            print("\nMLFlow run completed. View results with: mlflow ui")
        else:
            import matplotlib
            current_backend = matplotlib.get_backend().lower()
            # Only show if we have an interactive backend that supports show()
            # Skip for Agg (non-interactive) and headless environments
            if current_backend not in ('agg', 'template'):
                try:
                    plt.show()
                except Exception:
                    # Backend may not support show() - that's ok
                    pass
            plt.close(fig)
