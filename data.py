"""
Data utilities for loading and preprocessing datasets.
Provides DataLoader and common datasets.
"""

import numpy as np
from tensor import Tensor
from typing import Tuple, Optional, Callable, List
from abc import ABC, abstractmethod


class Dataset(ABC):
    """Base class for datasets."""

    @abstractmethod
    def __len__(self) -> int:
        """Return dataset size."""
        pass

    @abstractmethod
    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        """Get item at index."""
        pass


class TensorDataset(Dataset):
    """Dataset wrapping tensors."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        Initialize TensorDataset.

        Args:
            X: Feature array of shape (n_samples, ...)
            y: Target array of shape (n_samples, ...)
        """
        assert len(X) == len(y), "X and y must have same length"
        self.X = X.astype(np.float32) if not isinstance(X, np.ndarray) else X
        self.y = y.astype(np.float32) if not isinstance(y, np.ndarray) else y

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        """Get item at index."""
        return Tensor(self.X[idx]), Tensor(self.y[idx])


class DataLoader:
    """DataLoader for batching and shuffling data."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 32,
        shuffle: bool = False,
        drop_last: bool = False
    ):
        """
        Initialize DataLoader.

        Args:
            dataset: Dataset instance
            batch_size: Batch size
            shuffle: Whether to shuffle data
            drop_last: Whether to drop last incomplete batch
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        """Iterate over batches."""
        n = len(self.dataset)
        indices = np.arange(n)

        if self.shuffle:
            np.random.shuffle(indices)

        for start_idx in range(0, n, self.batch_size):
            end_idx = min(start_idx + self.batch_size, n)

            if self.drop_last and (end_idx - start_idx) < self.batch_size:
                break

            batch_indices = indices[start_idx:end_idx]
            batch_X = []
            batch_y = []

            for idx in batch_indices:
                X, y = self.dataset[idx]
                batch_X.append(X.data)
                batch_y.append(y.data)

            batch_X = Tensor(np.array(batch_X))
            batch_y = Tensor(np.array(batch_y))

            yield batch_X, batch_y

    def __len__(self) -> int:
        """Return number of batches."""
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        else:
            return (n + self.batch_size - 1) // self.batch_size


class MNIST(Dataset):
    """MNIST handwritten digit dataset."""

    def __init__(self, train: bool = True, normalize: bool = True, flatten: bool = False):
        """
        Initialize MNIST dataset.

        Args:
            train: Whether to load training or test set
            normalize: Whether to normalize pixel values to [0, 1]
            flatten: Whether to flatten images
        """
        self.train = train
        self.normalize = normalize
        self.flatten = flatten

        # For demo purposes, we'll create synthetic MNIST-like data
        # In production, you'd load the actual dataset
        if train:
            n_samples = 60000
        else:
            n_samples = 10000

        # Generate random images and labels
        self.X = np.random.randint(0, 256, (n_samples, 28, 28), dtype=np.uint8)
        self.y = np.random.randint(0, 10, (n_samples,), dtype=np.int32)

        if normalize:
            self.X = self.X.astype(np.float32) / 255.0

        if flatten:
            self.X = self.X.reshape(n_samples, -1)

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        """Get item at index."""
        return Tensor(self.X[idx]), Tensor(self.y[idx], requires_grad=False)


class CIFAR10(Dataset):
    """CIFAR-10 dataset."""

    def __init__(self, train: bool = True, normalize: bool = True):
        """
        Initialize CIFAR-10 dataset.

        Args:
            train: Whether to load training or test set
            normalize: Whether to normalize pixel values
        """
        self.train = train
        self.normalize = normalize

        if train:
            n_samples = 50000
        else:
            n_samples = 10000

        self.X = np.random.randint(0, 256, (n_samples, 3, 32, 32), dtype=np.uint8)
        self.y = np.random.randint(0, 10, (n_samples,), dtype=np.int32)

        if normalize:
            self.X = self.X.astype(np.float32) / 255.0

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        """Get item at index."""
        return Tensor(self.X[idx]), Tensor(self.y[idx], requires_grad=False)


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and test sets.

    Args:
        X: Feature array
        y: Target array
        test_size: Fraction of data for test set
        random_state: Random seed

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    if random_state is not None:
        np.random.seed(random_state)

    n = len(X)
    indices = np.random.permutation(n)
    split_idx = int(n * (1 - test_size))

    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def normalize(X: np.ndarray, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None):
    """
    Normalize data to zero mean and unit variance.

    Args:
        X: Data array
        mean: Pre-computed mean (if None, computed from data)
        std: Pre-computed std (if None, computed from data)

    Returns:
        Normalized data and (mean, std)
    """
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0) + 1e-8

    X_norm = (X - mean) / std
    return X_norm, (mean, std)


def standardize(X: np.ndarray) -> np.ndarray:
    """Standardize data to [0, 1] range."""
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    return (X - X_min) / (X_max - X_min + 1e-8)


class Sampler:
    """Base class for data samplers."""

    @abstractmethod
    def __iter__(self):
        """Iterate over sample indices."""
        pass


class RandomSampler(Sampler):
    """Random sampling without replacement."""

    def __init__(self, n_samples: int):
        """Initialize RandomSampler."""
        self.n_samples = n_samples

    def __iter__(self):
        """Yield random indices."""
        return iter(np.random.permutation(self.n_samples))


class SequentialSampler(Sampler):
    """Sequential sampling."""

    def __init__(self, n_samples: int):
        """Initialize SequentialSampler."""
        self.n_samples = n_samples

    def __iter__(self):
        """Yield indices in order."""
        return iter(np.arange(self.n_samples))


class WeightedRandomSampler(Sampler):
    """Weighted random sampling with replacement."""

    def __init__(self, weights: np.ndarray, n_samples: int, replacement: bool = True):
        """
        Initialize WeightedRandomSampler.

        Args:
            weights: Sample weights
            n_samples: Number of samples to draw
            replacement: Whether to sample with replacement
        """
        self.weights = weights / weights.sum()
        self.n_samples = n_samples
        self.replacement = replacement

    def __iter__(self):
        """Yield weighted random indices."""
        return iter(np.random.choice(
            len(self.weights),
            size=self.n_samples,
            replace=self.replacement,
            p=self.weights
        ))
