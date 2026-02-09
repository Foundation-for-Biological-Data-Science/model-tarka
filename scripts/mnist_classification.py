#!/usr/bin/env python3
"""Train an MNIST digit classifier using the model_tarka framework.

This script provides a command-line interface for training and testing
an MNIST classification model with MLflow experiment tracking.

Examples:
    # Full training and testing with MLflow
    python scripts/mnist_classification.py

    # Quick test without MLflow
    python scripts/mnist_classification.py --no-mlflow --epochs 2

    # Train only and save checkpoint
    python scripts/mnist_classification.py --train-only

    # Test from existing checkpoint
    python scripts/mnist_classification.py --test-only --run-id <mlflow_run_id>

    # Custom hyperparameters
    python scripts/mnist_classification.py --epochs 5 --batch-size 128 --learning-rate 0.0005
"""

import argparse
import torch

from model_tarka.applications.mnist import setup_mnist_workflow
from model_tarka.applications.mnist.config import MNISTModelConfig
from model_tarka.workflow import RuntimeMode


def main():
    """Parse arguments and run MNIST classification workflow."""
    parser = argparse.ArgumentParser(
        description='Train MNIST digit classifier',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Runtime mode options
    parser.add_argument('--no-mlflow', action='store_true',
                       help='Disable MLflow experiment tracking')
    parser.add_argument('--train-only', action='store_true',
                       help='Only run training phase and save checkpoint')
    parser.add_argument('--test-only', action='store_true',
                       help='Only run testing phase from checkpoint')
    parser.add_argument('--run-id', type=str,
                       help='MLflow run ID to load checkpoint from (for --test-only)')

    # Hyperparameter options
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs (default: 10)')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Training batch size (default: 64)')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--device', type=str,
                       help='Device to use (e.g., cpu, cuda, mps)')

    args = parser.parse_args()

    # Determine runtime mode
    mode = RuntimeMode.from_args(args.train_only, args.test_only)

    # Create configuration
    config = MNISTModelConfig(
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )

    # Override device if specified
    if args.device:
        config.device = torch.device(args.device)

    # Set up workflow runner
    runner = setup_mnist_workflow(config, enable_mlflow=not args.no_mlflow)

    # Run workflow
    runner.run(mode, args.run_id)


if __name__ == '__main__':
    main()
