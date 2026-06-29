"""
Loss functions for training neural networks.
Implements MSE, CrossEntropy, and other common losses.
"""

import numpy as np
from tensor import Tensor


class Loss:
    """Base class for loss functions."""

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute loss."""
        raise NotImplementedError


class MSELoss(Loss):
    """Mean Squared Error loss."""

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute MSE loss.

        Args:
            predictions: Predicted values
            targets: Target values

        Returns:
            Scalar loss tensor
        """
        diff = predictions - targets
        squared_diff = diff * diff
        return squared_diff.mean()


class MAELoss(Loss):
    """Mean Absolute Error loss."""

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute MAE loss.

        Args:
            predictions: Predicted values
            targets: Target values

        Returns:
            Scalar loss tensor
        """
        diff = predictions - targets
        abs_diff = Tensor(np.abs(diff.data), requires_grad=True)
        return abs_diff.mean()


class CrossEntropyLoss(Loss):
    """Cross entropy loss for classification.

    Assumes predictions are logits (not softmax).
    """

    def __init__(self, reduction: str = 'mean'):
        """
        Initialize cross entropy loss.

        Args:
            reduction: 'mean' or 'sum'
        """
        self.reduction = reduction

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute cross entropy loss.

        Args:
            predictions: Logits of shape (batch, num_classes)
            targets: Target class indices of shape (batch,)

        Returns:
            Scalar loss tensor
        """
        batch_size = predictions.shape[0]
        num_classes = predictions.shape[1]

        # Convert targets to one-hot
        targets_int = targets.data.astype(int)
        targets_one_hot = np.zeros((batch_size, num_classes), dtype=np.float32)
        targets_one_hot[np.arange(batch_size), targets_int] = 1.0

        # Compute softmax
        probs = predictions.softmax(axis=1)

        # Compute cross entropy
        epsilon = 1e-10
        probs_clipped = Tensor(np.clip(probs.data, epsilon, 1.0), requires_grad=True)
        log_probs = Tensor(np.log(probs_clipped.data), requires_grad=True)

        # Select log probabilities for correct classes
        ce = Tensor(np.zeros((batch_size,), dtype=np.float32), requires_grad=True)
        for i in range(batch_size):
            class_idx = targets_int[i]
            ce.data[i] = -log_probs.data[i, class_idx]

        if self.reduction == 'mean':
            return ce.mean()
        elif self.reduction == 'sum':
            return ce.sum()
        else:
            return ce


class BCELoss(Loss):
    """Binary Cross Entropy loss."""

    def __init__(self, reduction: str = 'mean'):
        """
        Initialize BCE loss.

        Args:
            reduction: 'mean' or 'sum'
        """
        self.reduction = reduction

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute BCE loss.

        Args:
            predictions: Predicted probabilities (after sigmoid)
            targets: Target binary labels

        Returns:
            Scalar loss tensor
        """
        epsilon = 1e-10
        pred_clipped = Tensor(np.clip(predictions.data, epsilon, 1 - epsilon), requires_grad=True)

        # BCE formula: -[y*log(p) + (1-y)*log(1-p)]
        log_pred = Tensor(np.log(pred_clipped.data), requires_grad=True)
        log_1_minus_pred = Tensor(np.log(1.0 - pred_clipped.data), requires_grad=True)

        loss = -(targets.data * log_pred.data + (1 - targets.data) * log_1_minus_pred.data)
        loss = Tensor(loss, requires_grad=True)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class HuberLoss(Loss):
    """Huber loss (smooth approximation of L1 loss)."""

    def __init__(self, delta: float = 1.0, reduction: str = 'mean'):
        """
        Initialize Huber loss.

        Args:
            delta: Transition point between quadratic and linear regions
            reduction: 'mean' or 'sum'
        """
        self.delta = delta
        self.reduction = reduction

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute Huber loss.

        Args:
            predictions: Predicted values
            targets: Target values

        Returns:
            Scalar loss tensor
        """
        diff = predictions - targets
        abs_diff = np.abs(diff.data)

        # Huber loss: 0.5*x^2 if |x| <= delta, delta*(|x| - 0.5*delta) otherwise
        loss = np.where(
            abs_diff <= self.delta,
            0.5 * (diff.data ** 2),
            self.delta * (abs_diff - 0.5 * self.delta)
        )

        loss = Tensor(loss, requires_grad=True)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class SmoothL1Loss(Loss):
    """Smooth L1 loss (same as Huber loss)."""

    def __init__(self, beta: float = 1.0, reduction: str = 'mean'):
        """
        Initialize Smooth L1 loss.

        Args:
            beta: Scaling parameter
            reduction: 'mean' or 'sum'
        """
        self.huber = HuberLoss(delta=beta, reduction=reduction)

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute Smooth L1 loss."""
        return self.huber(predictions, targets)


class KLDivLoss(Loss):
    """Kullback-Leibler Divergence loss."""

    def __init__(self, reduction: str = 'mean'):
        """
        Initialize KL Divergence loss.

        Args:
            reduction: 'mean' or 'sum'
        """
        self.reduction = reduction

    def __call__(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute KL divergence loss.

        Args:
            predictions: Predicted log probabilities
            targets: Target probabilities

        Returns:
            Scalar loss tensor
        """
        epsilon = 1e-10
        targets_clipped = np.clip(targets.data, epsilon, 1.0)

        kl = targets.data * (np.log(targets_clipped) - predictions.data)
        kl = Tensor(kl, requires_grad=True)

        if self.reduction == 'mean':
            return kl.mean()
        elif self.reduction == 'sum':
            return kl.sum()
        else:
            return kl


def accuracy(predictions: Tensor, targets: Tensor) -> float:
    """
    Compute classification accuracy.

    Args:
        predictions: Logits or probabilities of shape (batch, num_classes)
        targets: Target class indices of shape (batch,)

    Returns:
        Accuracy as a float between 0 and 1
    """
    pred_classes = np.argmax(predictions.data, axis=1)
    target_classes = targets.data.astype(int)
    correct = np.sum(pred_classes == target_classes)
    return correct / len(target_classes)


def top_k_accuracy(predictions: Tensor, targets: Tensor, k: int = 5) -> float:
    """
    Compute top-k classification accuracy.

    Args:
        predictions: Logits or probabilities of shape (batch, num_classes)
        targets: Target class indices of shape (batch,)
        k: Number of top predictions to consider

    Returns:
        Top-k accuracy as a float between 0 and 1
    """
    top_k_preds = np.argsort(predictions.data, axis=1)[:, -k:]
    target_classes = targets.data.astype(int)
    correct = np.sum([t in top_k for t, top_k in zip(target_classes, top_k_preds)])
    return correct / len(target_classes)
