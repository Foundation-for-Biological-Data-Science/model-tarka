"""Workflow runner generator for MNIST classification."""

import torch

from model_tarka.workflow import SupervisedWorkflowRunner

from . import model as mnist_model
from . import data as mnist_data
from . import metrics as mnist_metrics
from . import visualization as mnist_viz
from .config import MNISTModelConfig


def create_model(config):
    """Create MNIST model instance.

    Args:
        config: MNISTModelConfig instance

    Returns:
        MNISTModel instance
    """
    model = mnist_model.MNISTModel(config)
    return model.to(config.device)


def create_train_data(config):
    """Create MNIST training dataset.

    Args:
        config: MNISTModelConfig instance

    Returns:
        MNISTDataWrapper for training set
    """
    return mnist_data.MNISTDataWrapper(root=config.data_dir, train=True)


def create_test_data(config):
    """Create MNIST test dataset.

    Args:
        config: MNISTModelConfig instance

    Returns:
        MNISTDataWrapper for test set
    """
    return mnist_data.MNISTDataWrapper(root=config.data_dir, train=False)


def create_loss_fn():
    """Create loss function for MNIST classification.

    Returns:
        CrossEntropyLoss instance
    """
    return mnist_model.mnistLoss()


def create_optimizer(model, config):
    """Create optimizer for MNIST model.

    Args:
        model: MNISTModel instance
        config: MNISTModelConfig instance

    Returns:
        Adam optimizer
    """
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate)


def create_data_loader(dataset, config, shuffle=True):
    """Create data loader for MNIST dataset.

    Args:
        dataset: MNISTDataWrapper instance
        config: MNISTModelConfig instance
        shuffle: Whether to shuffle data

    Returns:
        PyTorch DataLoader
    """
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        pin_memory=(config.device.type == "cuda")
    )


def create_train_tracker():
    """Create metrics tracker for training phase.

    Returns:
        MNISTTrainingMetricsTracker instance
    """
    return mnist_metrics.MNISTTrainingMetricsTracker()


def create_test_tracker():
    """Create metrics tracker for testing phase.

    Returns:
        MNISTTestingMetricsTracker instance
    """
    return mnist_metrics.MNISTTestingMetricsTracker(sample_size=16)


def create_visualization(viz_data):
    """Create visualization from test results.

    Args:
        viz_data: Dictionary with 'x', 'y_true', 'y_pred' arrays

    Returns:
        Matplotlib Figure
    """
    return mnist_viz.create_mnist_visualization(viz_data, figsize=(12, 10))


def get_checkpoint_name(run_id):
    """Generate checkpoint filename.

    Args:
        run_id: MLflow run ID (or None)

    Returns:
        Checkpoint filename string
    """
    if run_id:
        return f"mnist_model_{run_id[:8]}"
    return "mnist_model"


def setup_mnist_workflow(config, enable_mlflow=True):
    """Configure and return a SupervisedWorkflowRunner for MNIST classification.

    Args:
        config: MNISTModelConfig instance
        enable_mlflow: Whether to enable MLflow experiment tracking

    Returns:
        Configured SupervisedWorkflowRunner instance
    """
    runner = SupervisedWorkflowRunner("mnist_classification", config, enable_mlflow)

    # Set up all workflow components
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
