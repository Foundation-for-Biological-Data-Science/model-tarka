"""Tests for MNIST classification application."""

import torch
import numpy as np
import pytest

from model_tarka.applications.mnist.config import MNISTModelConfig
from model_tarka.applications.mnist.model import MNISTModel
from model_tarka.applications.mnist import setup_mnist_workflow
from model_tarka.metric_helpers.classification_metrics import (
    compute_accuracy,
    compute_confusion_matrix,
    compute_per_class_accuracy,
    compute_weighted_precision,
    compute_weighted_recall,
    compute_weighted_f1
)


class TestMNISTConfig:
    """Tests for MNISTModelConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = MNISTModelConfig()

        assert config.hidden_units_1 == 128
        assert config.hidden_units_2 == 64
        assert config.dropout_rate == 0.2
        assert config.num_classes == 10
        assert config.n_epochs == 10
        assert config.learning_rate == 0.001
        assert config.batch_size == 64

    def test_custom_config(self):
        """Test custom configuration values."""
        config = MNISTModelConfig(
            hidden_units_1=256,
            n_epochs=5,
            learning_rate=0.0005
        )

        assert config.hidden_units_1 == 256
        assert config.n_epochs == 5
        assert config.learning_rate == 0.0005

    def test_config_to_dict(self):
        """Test conversion to dictionary."""
        config = MNISTModelConfig()
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert 'hidden_units_1' in config_dict
        assert 'n_epochs' in config_dict
        assert '_display_names' not in config_dict


class TestMNISTModel:
    """Tests for MNISTModel architecture."""

    def test_model_initialization(self):
        """Test model can be initialized."""
        config = MNISTModelConfig()
        model = MNISTModel(config)

        assert model is not None
        assert isinstance(model, torch.nn.Module)

    def test_forward_pass_shape(self):
        """Test forward pass produces correct output shape."""
        config = MNISTModelConfig()
        model = MNISTModel(config)

        # Create dummy input (batch_size=4, channels=1, height=28, width=28)
        x = torch.randn(4, 1, 28, 28)

        # Forward pass
        output = model(x)

        # Check output shape (batch_size=4, num_classes=10)
        assert output.shape == (4, 10)

    def test_forward_pass_no_nans(self):
        """Test forward pass produces valid outputs."""
        config = MNISTModelConfig()
        model = MNISTModel(config)

        x = torch.randn(2, 1, 28, 28)
        output = model(x)

        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


class TestClassificationMetrics:
    """Tests for classification metrics functions."""

    def test_accuracy_perfect(self):
        """Test accuracy computation with perfect predictions."""
        y_true = np.array([0, 1, 2, 3, 4])
        y_pred = np.array([0, 1, 2, 3, 4])

        acc = compute_accuracy(y_true, y_pred)
        assert acc == 1.0

    def test_accuracy_partial(self):
        """Test accuracy with partial correctness."""
        y_true = np.array([0, 1, 2, 3, 4])
        y_pred = np.array([0, 1, 1, 3, 4])  # 4/5 correct

        acc = compute_accuracy(y_true, y_pred)
        assert acc == 0.8

    def test_confusion_matrix_shape(self):
        """Test confusion matrix has correct shape."""
        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 1, 0, 2])

        cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)

        assert cm.shape == (3, 3)
        assert cm.sum() == len(y_true)

    def test_per_class_accuracy(self):
        """Test per-class accuracy computation."""
        # Perfect predictions for class 0, poor for class 1
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 1])  # All class 0 correct, only 1/3 class 1

        per_class_acc = compute_per_class_accuracy(y_true, y_pred, num_classes=2)

        assert per_class_acc[0] == 1.0
        assert per_class_acc[1] == pytest.approx(1/3, rel=1e-6)

    def test_weighted_metrics_range(self):
        """Test weighted metrics are in valid range [0, 1]."""
        y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 1, 0, 2, 2, 1, 1, 0])

        precision = compute_weighted_precision(y_true, y_pred, num_classes=3)
        recall = compute_weighted_recall(y_true, y_pred, num_classes=3)
        f1 = compute_weighted_f1(y_true, y_pred, num_classes=3)

        assert 0.0 <= precision <= 1.0
        assert 0.0 <= recall <= 1.0
        assert 0.0 <= f1 <= 1.0


class TestMNISTWorkflow:
    """Tests for MNIST workflow setup."""

    def test_workflow_setup(self):
        """Test setup_mnist_workflow returns configured runner."""
        config = MNISTModelConfig(n_epochs=1)
        runner = setup_mnist_workflow(config, enable_mlflow=False)

        assert runner is not None
        assert runner.experiment_name == "mnist_classification"

    def test_workflow_with_mlflow_disabled(self):
        """Test workflow can be created with MLflow disabled."""
        config = MNISTModelConfig()
        runner = setup_mnist_workflow(config, enable_mlflow=False)

        assert runner is not None
