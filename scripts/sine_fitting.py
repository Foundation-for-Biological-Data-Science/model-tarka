import torch
import argparse
import sys
from pathlib import Path
import model_tarka.applications.sine_metrics as sine_metrics
import model_tarka.applications.sine_visualization as sine_viz
import model_tarka.applications.sine_model as smod
from model_tarka.workflow import ExperimentContext, RuntimeMode, checkpoint_model, load_model_from_checkpoint
from model_tarka.applications.sine_config import SineModelConfig

# Parse command-line arguments FIRST (before matplotlib imports)
parser = argparse.ArgumentParser(description='Train a sine wave fitting model')
parser.add_argument('--no-mlflow', action='store_true',
                    help='Disable MLFlow logging')
parser.add_argument('--train-only', action='store_true',
                    help='Train only, save checkpoint and exit')
parser.add_argument('--test-only', action='store_true',
                    help='Test from checkpoint only (requires --run-id)')
parser.add_argument('--run-id', type=str,
                    help='MLflow run ID for test-only mode')

# Handle both command-line and IPython %run scenarios
if hasattr(sys, 'ps1') or 'IPython' in sys.modules:
    # Running in IPython - use default args if not provided
    args, unknown = parser.parse_known_args()
else:
    args = parser.parse_args()

# Validate runtime mode
try:
    mode = RuntimeMode.from_args(args.train_only, args.test_only)
except ValueError as e:
    parser.error(str(e))

if mode == RuntimeMode.TEST_ONLY and not args.run_id:
    parser.error("--test-only requires --run-id")

# Initialize experiment context (handles MLflow setup and matplotlib backend)
use_mlflow = not args.no_mlflow
context = ExperimentContext("sine_fitting", enable_mlflow=use_mlflow)

# Import matplotlib AFTER context initialization (backend configured)
import matplotlib.pyplot as plt

# Load configuration
config = SineModelConfig()

# Training block
if mode in (RuntimeMode.FULL, RuntimeMode.TRAIN_ONLY):
    print("training")

    # Start MLflow run and log config
    context.start_run()
    config.log_to_context(context)

    # Build model and data
    model = smod.sinmodel(config.hidden_units)
    train_data = smod.sindata(config.n_train_samples)
    loss_fn = smod.sinLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    batches = torch.utils.data.DataLoader(train_data, batch_size=config.batch_size, shuffle=True)

    # Training loop
    train_tracker = sine_metrics.SineTrainingMetricsTracker()

    for epoch in range(config.n_epochs):
        for x, y in batches:
            # Forward pass
            out = model(x)
            loss = loss_fn(out, y)

            # Track metrics
            train_tracker.add_batch(x.numpy(), y.numpy(),
                                    out.detach().numpy(), loss.item())

            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Log epoch metrics
        epoch_metrics = train_tracker.get_epoch_summary()
        context.log_metric("train_loss", epoch_metrics['avg_loss'], step=epoch)
        context.log_metric("train_mae", epoch_metrics['mae'], step=epoch)

        train_tracker.reset_epoch()

    # Always checkpoint model after training
    run_id = checkpoint_model(context, model)
    print(f"\nTraining complete. Model checkpointed to run: {run_id}")

    # Handle train-only mode: exit early
    if mode == RuntimeMode.TRAIN_ONLY:
        context.end_run()
        print(f"To test this checkpoint, run: python {__file__} --test-only --run-id {run_id}")
        sys.exit(0)

# Testing block
if mode in (RuntimeMode.FULL, RuntimeMode.TEST_ONLY):
    print("testing")

    # Load model if test-only mode
    if mode == RuntimeMode.TEST_ONLY:
        model = load_model_from_checkpoint(args.run_id)
        test_data = smod.sindata(config.n_test_samples)
        loss_fn = smod.sinLoss()
        # Start a new run for testing
        context.start_run(run_name=f"test_{args.run_id[:8]}")
        config.log_to_context(context)
    else:
        # Full mode: use existing model and data
        test_data = smod.sindata(config.n_test_samples)

    # Run test evaluation
    test_tracker = sine_metrics.SineTestingMetricsTracker(sample_size=2)

    for x, y in test_data:
        out = model(x) # pyright: ignore[reportPossiblyUnboundVariable]
        loss = loss_fn(out, y) # pyright: ignore[reportPossiblyUnboundVariable]
        test_tracker.add_batch(x.numpy(), out.detach().numpy(), y.numpy(), loss.item())

    # Compute and log test metrics
    test_metrics = test_tracker.get_test_summary()
    for metric_name, metric_value in test_metrics.items():
        context.log_metric(f"test_{metric_name}", metric_value)

    # Create visualization
    viz_data = test_tracker.get_visualization_data()
    fig = sine_viz.create_sine_prediction_plot(viz_data, figsize=(5, 4))

    if use_mlflow:
        fig_path = Path("test_predictions.png")
        fig.savefig(fig_path.name, dpi=150, bbox_inches='tight')
        plt.close(fig)
        context.log_artifact(fig_path.name)
        fig_path.unlink()

        context.end_run()
        print("\nMLFlow run completed. View results with: mlflow ui")
    else:
        # Only show if using interactive backend
        import matplotlib
        if matplotlib.get_backend().lower() != 'agg':
            plt.show()
        plt.close(fig)
