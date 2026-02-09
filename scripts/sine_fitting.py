"""
Sine wave fitting training script.

This is a lightweight wrapper that provides command-line interface to the
sine fitting workflow. The actual workflow configuration is in the
sine_lookup application module.

For interactive IPython usage, import setup_sine_workflow directly:
    >>> from model_tarka.applications.sine_lookup.generate_runner import setup_sine_workflow
    >>> from model_tarka.applications.sine_lookup.config import SineModelConfig
    >>> from model_tarka.workflow import RuntimeMode
    >>>
    >>> config = SineModelConfig(n_epochs=10)
    >>> runner = setup_sine_workflow(config, enable_mlflow=False)
    >>> runner.run(RuntimeMode.FULL)    
"""

import argparse
import sys

from model_tarka.workflow import RuntimeMode
from model_tarka.applications.sine_lookup.generate_runner import setup_sine_workflow
from model_tarka.applications.sine_lookup.config import SineModelConfig


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train a sine wave fitting model')
    parser.add_argument('--no-mlflow', action='store_true',
                        help='Disable MLFlow logging')
    parser.add_argument('--train-only', action='store_true',
                        help='Train only, save checkpoint and exit')
    parser.add_argument('--test-only', action='store_true',
                        help='Test from checkpoint only (requires --run-id)')
    parser.add_argument('--run-id', type=str,
                        help='MLflow run ID for test-only mode')
    parser.add_argument('--device', type=str,
                        help='Device to use (e.g., cpu, cuda, mps)')

    # Handle both command-line and IPython %run scenarios
    if hasattr(sys, 'ps1') or 'IPython' in sys.modules:
        args, unknown = parser.parse_known_args()
    else:
        args = parser.parse_args()

    # Validate runtime mode
    try:
        mode = RuntimeMode.from_args(args.train_only, args.test_only)
        print(mode)
    except ValueError as e:
        parser.error(str(e))

    if mode == RuntimeMode.TEST_ONLY and not args.run_id:
        parser.error("--test-only requires --run-id")

    # Create configuration and runner
    config = SineModelConfig()
    if args.device:
        import torch
        config.device = torch.device(args.device)
    use_mlflow = not args.no_mlflow

    # Setup and run workflow
    runner = setup_sine_workflow(config, use_mlflow)
    runner.run(mode, args.run_id)
