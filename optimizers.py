"""
Optimization algorithms for training neural networks.
Implements SGD, Adam, and other optimizers.
"""

import numpy as np
from typing import List
from tensor import Tensor


class Optimizer:
    """Base class for optimizers."""

    def __init__(self, parameters: List[Tensor], lr: float = 0.01):
        """
        Initialize optimizer.

        Args:
            parameters: List of tensors to optimize
            lr: Learning rate
        """
        self.parameters = parameters
        self.lr = lr

    def step(self) -> None:
        """Perform optimization step."""
        raise NotImplementedError

    def zero_grad(self) -> None:
        """Reset gradients."""
        for param in self.parameters:
            param.zero_grad()


class SGD(Optimizer):
    """Stochastic Gradient Descent with optional momentum."""

    def __init__(self, parameters: List[Tensor], lr: float = 0.01, momentum: float = 0.0, weight_decay: float = 0.0):
        """
        Initialize SGD optimizer.

        Args:
            parameters: List of tensors to optimize
            lr: Learning rate
            momentum: Momentum coefficient
            weight_decay: L2 regularization coefficient
        """
        super().__init__(parameters, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocity = [np.zeros_like(p.data) for p in parameters]

    def step(self) -> None:
        """Perform SGD update step."""
        for i, param in enumerate(self.parameters):
            if param.grad is not None:
                # L2 regularization
                grad = param.grad.copy()
                if self.weight_decay > 0:
                    grad = grad + self.weight_decay * param.data

                # Momentum update
                if self.momentum > 0:
                    self.velocity[i] = self.momentum * self.velocity[i] - self.lr * grad
                    param.data = param.data + self.velocity[i]
                else:
                    param.data = param.data - self.lr * grad


class Adam(Optimizer):
    """Adam optimizer (Adaptive Moment Estimation)."""

    def __init__(
        self,
        parameters: List[Tensor],
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0
    ):
        """
        Initialize Adam optimizer.

        Args:
            parameters: List of tensors to optimize
            lr: Learning rate
            beta1: Exponential decay rate for first moment
            beta2: Exponential decay rate for second moment
            eps: Small value for numerical stability
            weight_decay: L2 regularization coefficient
        """
        super().__init__(parameters, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay

        # Initialize moment estimates
        self.m = [np.zeros_like(p.data) for p in parameters]  # First moment
        self.v = [np.zeros_like(p.data) for p in parameters]  # Second moment
        self.t = 0  # Timestep

    def step(self) -> None:
        """Perform Adam update step."""
        self.t += 1

        for i, param in enumerate(self.parameters):
            if param.grad is not None:
                grad = param.grad.copy()

                # L2 regularization
                if self.weight_decay > 0:
                    grad = grad + self.weight_decay * param.data

                # Update biased first moment estimate
                self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad

                # Update biased second raw moment estimate
                self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad ** 2)

                # Compute bias-corrected first moment estimate
                m_hat = self.m[i] / (1 - self.beta1 ** self.t)

                # Compute bias-corrected second raw moment estimate
                v_hat = self.v[i] / (1 - self.beta2 ** self.t)

                # Update parameters
                param.data = param.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class RMSprop(Optimizer):
    """RMSprop optimizer (Root Mean Square Propagation)."""

    def __init__(
        self,
        parameters: List[Tensor],
        lr: float = 0.01,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0
    ):
        """
        Initialize RMSprop optimizer.

        Args:
            parameters: List of tensors to optimize
            lr: Learning rate
            alpha: Decay rate
            eps: Small value for numerical stability
            weight_decay: L2 regularization coefficient
        """
        super().__init__(parameters, lr)
        self.alpha = alpha
        self.eps = eps
        self.weight_decay = weight_decay
        self.square_avg = [np.zeros_like(p.data) for p in parameters]

    def step(self) -> None:
        """Perform RMSprop update step."""
        for i, param in enumerate(self.parameters):
            if param.grad is not None:
                grad = param.grad.copy()

                # L2 regularization
                if self.weight_decay > 0:
                    grad = grad + self.weight_decay * param.data

                # Update square average
                self.square_avg[i] = self.alpha * self.square_avg[i] + (1 - self.alpha) * (grad ** 2)

                # Update parameters
                param.data = param.data - self.lr * grad / (np.sqrt(self.square_avg[i]) + self.eps)


class AdaGrad(Optimizer):
    """AdaGrad optimizer (Adaptive Gradient)."""

    def __init__(
        self,
        parameters: List[Tensor],
        lr: float = 0.01,
        eps: float = 1e-8,
        weight_decay: float = 0.0
    ):
        """
        Initialize AdaGrad optimizer.

        Args:
            parameters: List of tensors to optimize
            lr: Learning rate
            eps: Small value for numerical stability
            weight_decay: L2 regularization coefficient
        """
        super().__init__(parameters, lr)
        self.eps = eps
        self.weight_decay = weight_decay
        self.sum_of_squares = [np.zeros_like(p.data) for p in parameters]

    def step(self) -> None:
        """Perform AdaGrad update step."""
        for i, param in enumerate(self.parameters):
            if param.grad is not None:
                grad = param.grad.copy()

                # L2 regularization
                if self.weight_decay > 0:
                    grad = grad + self.weight_decay * param.data

                # Accumulate squared gradients
                self.sum_of_squares[i] = self.sum_of_squares[i] + (grad ** 2)

                # Update parameters
                param.data = param.data - self.lr * grad / (np.sqrt(self.sum_of_squares[i]) + self.eps)


class LRScheduler:
    """Base class for learning rate schedulers."""

    def __init__(self, optimizer: Optimizer, last_epoch: int = -1):
        """
        Initialize learning rate scheduler.

        Args:
            optimizer: Optimizer instance
            last_epoch: Last epoch index
        """
        self.optimizer = optimizer
        self.last_epoch = last_epoch

    def step(self, epoch: int = None) -> None:
        """Update learning rate."""
        raise NotImplementedError


class StepLRScheduler(LRScheduler):
    """Learning rate scheduler with step decay."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1, last_epoch: int = -1):
        """
        Initialize step LR scheduler.

        Args:
            optimizer: Optimizer instance
            step_size: Number of epochs after which to decay
            gamma: Multiplicative factor
            last_epoch: Last epoch index
        """
        super().__init__(optimizer, last_epoch)
        self.step_size = step_size
        self.gamma = gamma

    def step(self, epoch: int = None) -> None:
        """Update learning rate."""
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch

        if epoch % self.step_size == 0:
            self.optimizer.lr = self.optimizer.lr * self.gamma


class ExponentialLRScheduler(LRScheduler):
    """Learning rate scheduler with exponential decay."""

    def __init__(self, optimizer: Optimizer, gamma: float = 0.99, last_epoch: int = -1):
        """
        Initialize exponential LR scheduler.

        Args:
            optimizer: Optimizer instance
            gamma: Multiplicative factor per epoch
            last_epoch: Last epoch index
        """
        super().__init__(optimizer, last_epoch)
        self.gamma = gamma

    def step(self, epoch: int = None) -> None:
        """Update learning rate."""
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch

        self.optimizer.lr = self.optimizer.lr * self.gamma


class CosineAnnealingLRScheduler(LRScheduler):
    """Learning rate scheduler with cosine annealing."""

    def __init__(self, optimizer: Optimizer, T_max: int, eta_min: float = 0, last_epoch: int = -1):
        """
        Initialize cosine annealing LR scheduler.

        Args:
            optimizer: Optimizer instance
            T_max: Maximum number of iterations
            eta_min: Minimum learning rate
            last_epoch: Last epoch index
        """
        super().__init__(optimizer, last_epoch)
        self.T_max = T_max
        self.eta_min = eta_min
        self.base_lr = optimizer.lr

    def step(self, epoch: int = None) -> None:
        """Update learning rate."""
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch

        self.optimizer.lr = self.eta_min + (self.base_lr - self.eta_min) * (1 + np.cos(np.pi * epoch / self.T_max)) / 2
