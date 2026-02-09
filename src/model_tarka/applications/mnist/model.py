"""MNIST digit classification model architecture."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MNISTModelConfig


class MNISTModel(nn.Module):
    """Multi-layer perceptron for MNIST digit classification.

    Architecture: 784 (28x28 flattened) -> 128 -> 64 -> 10
    Uses ReLU activations and dropout for regularization.
    """

    def __init__(self, config: MNISTModelConfig):
        """Initialize MNIST classification model.

        Args:
            config: MNISTModelConfig instance
        """
        super().__init__()

        self.flatten = nn.Flatten()

        # Layer 1: 784 -> hidden_units_1
        self.l1 = nn.Linear(784, config.hidden_units_1)
        self.dropout1 = nn.Dropout(config.dropout_rate)

        # Layer 2: hidden_units_1 -> hidden_units_2
        self.l2 = nn.Linear(config.hidden_units_1, config.hidden_units_2)
        self.dropout2 = nn.Dropout(config.dropout_rate)

        # Layer 3: hidden_units_2 -> num_classes
        self.l3 = nn.Linear(config.hidden_units_2, config.num_classes)

    def forward(self, x):
        """Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28)

        Returns:
            Logits of shape (batch_size, num_classes)
            Note: No softmax applied - CrossEntropyLoss handles this
        """
        x = self.flatten(x)  # (batch_size, 784)

        x = self.l1(x)
        x = F.relu(x)
        x = self.dropout1(x)

        x = self.l2(x)
        x = F.relu(x)
        x = self.dropout2(x)

        x = self.l3(x)  # Logits

        return x


# Loss function for MNIST classification
mnistLoss = torch.nn.CrossEntropyLoss
