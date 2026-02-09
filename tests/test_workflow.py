# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT
"""Tests for workflow utilities: checkpointing, context management, and nested runs."""

import tempfile
import shutil
from pathlib import Path
import torch
import torch.nn as nn
import mlflow
import pytest

from model_tarka.workflow import (
    ExperimentContext,
    checkpoint_model,
    load_model_from_checkpoint
)


class SimpleModel(nn.Module):
    """Simple model for testing."""
    def __init__(self, input_size=10, hidden_size=5, output_size=1):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


@pytest.fixture
def temp_mlruns():
    """Create a temporary MLflow tracking directory."""
    temp_dir = tempfile.mkdtemp()
    tracking_uri = f"file:{temp_dir}/mlruns"
    yield tracking_uri, temp_dir
    # Cleanup - end runs BEFORE deleting directory
    if mlflow.active_run():
        mlflow.end_run()
    shutil.rmtree(temp_dir)


def test_checkpoint_model_with_mlflow(temp_mlruns):
    """Test checkpointing a model with MLflow enabled."""
    tracking_uri, temp_dir = temp_mlruns

    # Create context and start run
    context = ExperimentContext(
        "test_experiment",
        tracking_uri=tracking_uri,
        enable_mlflow=True
    )
    context.start_run()

    # Create and checkpoint model
    model = SimpleModel()
    checkpoint_name = "test_model"
    run_id = checkpoint_model(context, model, checkpoint_name=checkpoint_name)

    # Verify run_id was returned
    assert run_id is not None
    assert isinstance(run_id, str)
    assert len(run_id) > 0

    context.end_run()

    # Verify checkpoint can be loaded back (functional test)
    loaded_model = load_model_from_checkpoint(
        run_id,
        checkpoint_name=checkpoint_name,
        tracking_uri=tracking_uri
    )
    assert loaded_model is not None
    assert isinstance(loaded_model, SimpleModel)


def test_checkpoint_model_without_mlflow():
    """Test checkpointing returns None when MLflow disabled."""
    context = ExperimentContext(
        "test_experiment",
        enable_mlflow=False
    )

    model = SimpleModel()
    run_id = checkpoint_model(context, model, checkpoint_name="test_model")

    # Should return None when MLflow disabled
    assert run_id is None


def test_checkpoint_and_load_roundtrip(temp_mlruns):
    """Test saving and loading a model preserves weights."""
    tracking_uri, temp_dir = temp_mlruns

    # Create and checkpoint model
    context = ExperimentContext(
        "test_experiment",
        tracking_uri=tracking_uri,
        enable_mlflow=True
    )
    context.start_run()

    # Create model with specific weights
    original_model = SimpleModel(input_size=10, hidden_size=5, output_size=1)
    with torch.no_grad():
        original_model.fc1.weight.fill_(1.0)
        original_model.fc1.bias.fill_(0.5)
        original_model.fc2.weight.fill_(2.0)
        original_model.fc2.bias.fill_(0.1)

    # Checkpoint the model
    checkpoint_name = "roundtrip_model"
    run_id = checkpoint_model(context, original_model, checkpoint_name=checkpoint_name)
    context.end_run()

    # Load the model back
    loaded_model = load_model_from_checkpoint(
        run_id,
        checkpoint_name=checkpoint_name,
        tracking_uri=tracking_uri
    )

    # Verify weights match
    assert torch.allclose(original_model.fc1.weight, loaded_model.fc1.weight)
    assert torch.allclose(original_model.fc1.bias, loaded_model.fc1.bias)
    assert torch.allclose(original_model.fc2.weight, loaded_model.fc2.weight)
    assert torch.allclose(original_model.fc2.bias, loaded_model.fc2.bias)

    # Verify predictions match
    test_input = torch.randn(3, 10)
    with torch.no_grad():
        original_output = original_model(test_input)
        loaded_output = loaded_model(test_input)

    assert torch.allclose(original_output, loaded_output, atol=1e-6)


def test_start_nested_run_creates_parent_child_relationship(temp_mlruns):
    """Test that start_nested_run creates proper parent-child relationship."""
    tracking_uri, temp_dir = temp_mlruns

    # Create parent run
    context = ExperimentContext(
        "test_experiment",
        tracking_uri=tracking_uri,
        enable_mlflow=True
    )
    context.start_run(run_name="parent_run")
    parent_run_id = context.get_run_id()
    context.log_metric("parent_metric", 1.0)
    context.end_run()

    # Create child run
    context.start_nested_run(parent_run_id=parent_run_id, run_name="child_run")
    child_run_id = context.get_run_id()
    context.log_metric("child_metric", 2.0)
    context.end_run()

    # Verify parent-child relationship via MLflow API
    mlflow.set_tracking_uri(tracking_uri)

    parent_run = mlflow.get_run(parent_run_id)
    child_run = mlflow.get_run(child_run_id)

    # Verify parent has the metric
    assert "parent_metric" in parent_run.data.metrics
    assert parent_run.data.metrics["parent_metric"] == 1.0

    # Verify child has the metric and parent tag
    assert "child_metric" in child_run.data.metrics
    assert child_run.data.metrics["child_metric"] == 2.0
    assert "mlflow.parentRunId" in child_run.data.tags
    assert child_run.data.tags["mlflow.parentRunId"] == parent_run_id


def test_start_nested_run_without_mlflow():
    """Test that start_nested_run is a no-op when MLflow disabled."""
    context = ExperimentContext(
        "test_experiment",
        enable_mlflow=False
    )

    # Should not raise error
    context.start_nested_run(parent_run_id="fake_id", run_name="test")

    # Should return None for run_id
    assert context.get_run_id() is None


def test_start_nested_run_with_invalid_parent_id(temp_mlruns):
    """Test that start_nested_run raises clear error for invalid parent ID."""
    tracking_uri, temp_dir = temp_mlruns

    context = ExperimentContext(
        "test_experiment",
        tracking_uri=tracking_uri,
        enable_mlflow=True
    )

    # Should raise MlflowException for invalid parent_run_id
    with pytest.raises(Exception) as exc_info:
        context.start_nested_run(
            parent_run_id="invalid_run_id_12345",
            run_name="child"
        )

    # Verify it's an MLflow-related error
    assert "invalid_run_id_12345" in str(exc_info.value).lower() or "not found" in str(exc_info.value).lower()


def test_multiple_nested_runs_same_parent(temp_mlruns):
    """Test creating multiple child runs under the same parent."""
    tracking_uri, temp_dir = temp_mlruns

    # Create parent run
    context = ExperimentContext(
        "test_experiment",
        tracking_uri=tracking_uri,
        enable_mlflow=True
    )
    context.start_run(run_name="parent_run")
    parent_run_id = context.get_run_id()
    context.end_run()

    # Create multiple child runs
    child_run_ids = []
    for i in range(3):
        context.start_nested_run(
            parent_run_id=parent_run_id,
            run_name=f"child_run_{i}"
        )
        child_run_ids.append(context.get_run_id())
        context.log_metric(f"metric_{i}", float(i))
        context.end_run()

    # Verify all children have the same parent
    mlflow.set_tracking_uri(tracking_uri)
    for child_id in child_run_ids:
        child_run = mlflow.get_run(child_id)
        assert child_run.data.tags["mlflow.parentRunId"] == parent_run_id

    # Verify all child runs are unique
    assert len(child_run_ids) == len(set(child_run_ids))


def test_experiment_context_get_run_id(temp_mlruns):
    """Test get_run_id returns correct ID when run is active."""
    tracking_uri, temp_dir = temp_mlruns

    context = ExperimentContext(
        "test_experiment",
        tracking_uri=tracking_uri,
        enable_mlflow=True
    )

    # Before starting run
    assert context.get_run_id() is None

    # After starting run
    context.start_run()
    run_id = context.get_run_id()
    assert run_id is not None
    assert isinstance(run_id, str)
    assert len(run_id) == 32  # MLflow run IDs are 32 chars

    # After ending run
    context.end_run()
    assert context.get_run_id() is None


def test_checkpoint_with_unique_names(temp_mlruns):
    """Test that different checkpoint names create separate artifacts."""
    tracking_uri, temp_dir = temp_mlruns

    context = ExperimentContext(
        "test_experiment",
        tracking_uri=tracking_uri,
        enable_mlflow=True
    )
    context.start_run()

    # Create two models with different architectures
    model1 = SimpleModel(hidden_size=5)
    model2 = SimpleModel(hidden_size=10)

    # Checkpoint with different names
    run_id = checkpoint_model(context, model1, checkpoint_name="model_v1")
    checkpoint_model(context, model2, checkpoint_name="model_v2")

    context.end_run()

    # Load and verify both checkpoints work and are different
    loaded1 = load_model_from_checkpoint(run_id, "model_v1", tracking_uri)
    loaded2 = load_model_from_checkpoint(run_id, "model_v2", tracking_uri)

    # Verify both loaded successfully
    assert loaded1 is not None
    assert loaded2 is not None

    # Verify architectures differ (hidden_size 5 vs 10)
    assert loaded1.fc1.weight.shape != loaded2.fc1.weight.shape
    assert loaded1.fc1.weight.shape == (5, 10)  # hidden_size=5
    assert loaded2.fc1.weight.shape == (10, 10)  # hidden_size=10
