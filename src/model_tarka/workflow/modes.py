# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

"""
Runtime modes and model checkpoint utilities.

Supports train-only, test-only, and full workflow modes with MLflow
checkpoint management.
"""

from enum import Enum
from typing import Optional, Any
import mlflow
import mlflow.pytorch as mtch


class RuntimeMode(Enum):
    """
    Workflow execution modes.

    FULL: Complete train + test workflow (default)
    TRAIN_ONLY: Train model and checkpoint, skip testing
    TEST_ONLY: Load checkpoint and test, skip training
    """
    FULL = "full"
    TRAIN_ONLY = "train_only"
    TEST_ONLY = "test_only"

    @classmethod
    def from_args(cls, train_only: bool, test_only: bool) -> 'RuntimeMode':
        """
        Create RuntimeMode from CLI flags.

        Args:
            train_only: --train-only flag
            test_only: --test-only flag

        Returns:
            Appropriate RuntimeMode

        Raises:
            ValueError: If both flags are True (invalid combination)

        Example:
            >>> mode = RuntimeMode.from_args(train_only=False, test_only=False)
            >>> mode == RuntimeMode.FULL
            True
        """
        if train_only and test_only:
            raise ValueError("Cannot specify both --train-only and --test-only")

        if train_only:
            return cls.TRAIN_ONLY
        elif test_only:
            return cls.TEST_ONLY
        else:
            return cls.FULL


def checkpoint_model(
    context: Any,
    model: Any,
    checkpoint_name: str = "checkpoint"
) -> Optional[str]:
    """
    Save model checkpoint to MLflow.

    Args:
        context: ExperimentContext with active run
        model: Model to checkpoint (typically torch.nn.Module)
        checkpoint_name: Name for the checkpoint artifact

    Returns:
        Run ID if successful, None if MLflow disabled

    Example:
        >>> context = ExperimentContext("experiment", enable_mlflow=True)
        >>> context.start_run()
        >>> # ... train model ...
        >>> run_id = checkpoint_model(context, model)
        >>> print(f"Checkpoint saved to run: {run_id}")
    """
    run_id = context.get_run_id()
    if run_id is None:
        return None

    # Use context.log_model which handles PyTorch detection
    context.log_model(
        model,
        name=checkpoint_name,
        pip_requirements=[]  # Suppress pip version warning
    )

    return run_id


def load_model_from_checkpoint(
    run_id: str,
    checkpoint_name: str = "checkpoint",
    tracking_uri: str = "file:./mlruns"
) -> Any:
    """
    Load model from MLflow checkpoint.

    Args:
        run_id: MLflow run ID containing the checkpoint
        checkpoint_name: Name of the checkpoint artifact
        tracking_uri: MLflow tracking URI (should match training run)

    Returns:
        Loaded model object

    Raises:
        mlflow.exceptions.MlflowException: If run or checkpoint not found

    Example:
        >>> model = load_model_from_checkpoint(
        ...     run_id="abc123",
        ...     checkpoint_name="checkpoint"
        ... )
    """
    # Set tracking URI to find the run
    mlflow.set_tracking_uri(tracking_uri)

    # Construct model URI
    model_uri = f"runs:/{run_id}/{checkpoint_name}"

    # Load PyTorch model
    model = mtch.load_model(model_uri)

    return model
