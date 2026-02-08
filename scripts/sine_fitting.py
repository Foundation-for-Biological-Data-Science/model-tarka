import torch
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import argparse
import sys
from pathlib import Path

import model_tarka.applications.sine_metrics as sine_metrics
import model_tarka.applications.sine_visualization as sine_viz
import model_tarka.applications.sine_model as smod


# Parse command-line arguments
parser = argparse.ArgumentParser(description='Train a sine wave fitting model')
parser.add_argument('--no-mlflow', action='store_true',
                    help='Disable MLFlow logging')
# Handle both command-line and IPython %run scenarios
if hasattr(sys, 'ps1') or 'IPython' in sys.modules:
    # Running in IPython - use default args if not provided
    args, unknown = parser.parse_known_args()
else:
    args = parser.parse_args()

use_mlflow = not args.no_mlflow

# Configure MLFlow to use local file-based tracking
if use_mlflow:
    # End any existing run (useful for IPython re-runs)
    if mlflow.active_run():
        mlflow.end_run()

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("sine_fitting")

# Define hyperparameters
hidden_n = 20
learning_rate = 0.001
batch_size = 32
n_epochs = 2000
n_train_samples = 500
n_test_samples = 200

# Start MLFlow run
if use_mlflow:
    mlflow.start_run()

    # Log hyperparameters
    mlflow.log_param("hidden_units", hidden_n)
    mlflow.log_param("learning_rate", learning_rate)
    mlflow.log_param("batch_size", batch_size)
    mlflow.log_param("epochs", n_epochs)
    mlflow.log_param("train_samples", n_train_samples)
    mlflow.log_param("test_samples", n_test_samples)

# build a 2-layer MLP model
model = smod.sinmodel(hidden_n)
train_data = smod.sindata(n_train_samples)
test_data = smod.sindata(n_test_samples)
loss_fn = smod.sinLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
batches = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)

#
print("training")
train_tracker = sine_metrics.SineTrainingMetricsTracker()

for epoch in range(n_epochs):
    for x, y in batches:
        # Training code
        out = model(x)
        loss = loss_fn(out, y)

        # Track metrics (note: now passes x values)
        train_tracker.add_batch(x.numpy(), y.numpy(), 
                                out.detach().numpy(), loss.item())

        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Log epoch metrics
    epoch_metrics = train_tracker.get_epoch_summary()
    if use_mlflow:
        mlflow.log_metric("train_loss", epoch_metrics['avg_loss'], step=epoch)
        mlflow.log_metric("train_mae", epoch_metrics['mae'], step=epoch)

    train_tracker.reset_epoch()

#
print("testing")

test_tracker = sine_metrics.SineTestingMetricsTracker(sample_size=2)

for x, y in test_data:
    out = model(x)
    loss = loss_fn(out, y)
    test_tracker.add_batch(x.numpy(), out.detach().numpy(), y.numpy(), loss.item())

# Compute metrics
test_metrics = test_tracker.get_test_summary()

if use_mlflow:
    for metric_name, metric_value in test_metrics.items():
        mlflow.log_metric(f"test_{metric_name}", metric_value)

# Create visualization comparing predictions to ground truth
viz_data = test_tracker.get_visualization_data()
fig = sine_viz.create_sine_prediction_plot(viz_data)

if use_mlflow:
    fig_path = Path("test_predictions.png")
    fig.savefig(fig_path.name, dpi=150, bbox_inches='tight')
    mlflow.log_artifact(fig_path.name)
    fig_path.unlink()

    # Log random example
    example = test_tracker.get_random_example(n=1)
    mlflow.log_param("example_x", float(example['x'][0]))
    mlflow.log_metric("example_truth", float(example['y_true'][0]))
    mlflow.log_metric("example_prediction", float(example['y_pred'][0]))
    mlflow.log_metric("example_error", float(abs(example['residuals'][0])))

    mlflow.pytorch.log_model(model, "model") # type: ignore

    mlflow.end_run()
    print("\nMLFlow run completed. View results with: mlflow ui")
else:
    plt.show()

plt.close(fig)





