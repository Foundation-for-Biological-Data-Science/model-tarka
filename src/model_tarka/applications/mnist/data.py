"""MNIST dataset wrapper for model_tarka framework."""

import torch
from torchvision import datasets, transforms


class MNISTDataWrapper:
    """Wrapper for torchvision MNIST dataset.

    Applies standard MNIST preprocessing:
    - Convert to tensor
    - Normalize with MNIST mean (0.1307) and std (0.3081)
    """

    def __init__(self, root: str, train: bool = True):
        """Initialize MNIST dataset wrapper.

        Args:
            root: Directory to download/load MNIST data
            train: If True, use training set; if False, use test set
        """
        self.dataset = datasets.MNIST(
            root=root,
            train=train,
            download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean/std
            ])
        )

    def __len__(self):
        """Return dataset size."""
        return len(self.dataset)

    def __getitem__(self, idx):
        """Get a single sample.

        Args:
            idx: Sample index

        Returns:
            Tuple of (image, label) where:
                - image: Tensor of shape (1, 28, 28)
                - label: Integer class label (will be converted to tensor by DataLoader)
        """
        image, label = self.dataset[idx]
        return (image, label)
