"""
Core tensor class implementing automatic differentiation (autograd).
This module provides the foundation for the automatic differentiation engine.
"""

import numpy as np
from typing import Callable, Set, Optional, Tuple, Union


class Tensor:
    """
    A tensor with automatic differentiation support.

    Represents a multi-dimensional array with tracking of operations for backward pass.
    Supports computational graph construction and gradient computation via backpropagation.
    """

    def __init__(
        self,
        data: Union[np.ndarray, list, float, int],
        _children: Tuple["Tensor", ...] = (),
        _op: str = "",
        requires_grad: bool = False
    ):
        """
        Initialize a Tensor.

        Args:
            data: Array-like data (numpy array, list, or scalar)
            _children: Child tensors in computational graph (internal)
            _op: Operation name (internal)
            requires_grad: Whether to track gradients for this tensor
        """
        # Convert input to numpy array
        if not isinstance(data, np.ndarray):
            data = np.array(data, dtype=np.float32)
        else:
            data = data.astype(np.float32)

        self.data = data
        self.requires_grad = requires_grad
        self.grad = None

        # Computational graph tracking
        self._backward = lambda: None
        self._children = _children
        self._op = _op

    @property
    def shape(self) -> Tuple[int, ...]:
        """Return shape of the tensor."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Return number of dimensions."""
        return self.data.ndim

    @property
    def size(self) -> int:
        """Return total number of elements."""
        return self.data.size

    def __repr__(self) -> str:
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"

    # ============== Arithmetic Operations ==============

    def __add__(self, other: Union["Tensor", float, int]) -> "Tensor":
        """Addition operation."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data + other.data,
            _children=(self, other),
            _op="add",
            requires_grad=self.requires_grad or other.requires_grad
        )

        def backward():
            if self.requires_grad:
                # Gradient broadcast handling
                grad_self = out.grad
                while grad_self.ndim > self.data.ndim:
                    grad_self = grad_self.sum(axis=0)
                for i, dim in enumerate(self.data.shape):
                    if dim == 1:
                        grad_self = grad_self.sum(axis=i, keepdims=True)
                self.grad = grad_self if self.grad is None else self.grad + grad_self

            if other.requires_grad:
                grad_other = out.grad
                while grad_other.ndim > other.data.ndim:
                    grad_other = grad_other.sum(axis=0)
                for i, dim in enumerate(other.data.shape):
                    if dim == 1:
                        grad_other = grad_other.sum(axis=i, keepdims=True)
                other.grad = grad_other if other.grad is None else other.grad + grad_other

        out._backward = backward
        return out

    def __radd__(self, other: Union[float, int]) -> "Tensor":
        """Right addition."""
        return self.__add__(other)

    def __sub__(self, other: Union["Tensor", float, int]) -> "Tensor":
        """Subtraction operation."""
        return self + (-other if isinstance(other, Tensor) else -1 * other)

    def __rsub__(self, other: Union[float, int]) -> "Tensor":
        """Right subtraction."""
        return Tensor(other) - self

    def __mul__(self, other: Union["Tensor", float, int]) -> "Tensor":
        """Multiplication operation."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data * other.data,
            _children=(self, other),
            _op="mul",
            requires_grad=self.requires_grad or other.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad_self = out.grad * other.data
                while grad_self.ndim > self.data.ndim:
                    grad_self = grad_self.sum(axis=0)
                for i, dim in enumerate(self.data.shape):
                    if dim == 1:
                        grad_self = grad_self.sum(axis=i, keepdims=True)
                self.grad = grad_self if self.grad is None else self.grad + grad_self

            if other.requires_grad:
                grad_other = out.grad * self.data
                while grad_other.ndim > other.data.ndim:
                    grad_other = grad_other.sum(axis=0)
                for i, dim in enumerate(other.data.shape):
                    if dim == 1:
                        grad_other = grad_other.sum(axis=i, keepdims=True)
                other.grad = grad_other if other.grad is None else other.grad + grad_other

        out._backward = backward
        return out

    def __rmul__(self, other: Union[float, int]) -> "Tensor":
        """Right multiplication."""
        return self.__mul__(other)

    def __truediv__(self, other: Union["Tensor", float, int]) -> "Tensor":
        """Division operation."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * (other ** -1)

    def __neg__(self) -> "Tensor":
        """Negation operation."""
        return self * -1

    def __pow__(self, other: Union["Tensor", float, int]) -> "Tensor":
        """Power operation."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data ** other.data,
            _children=(self, other),
            _op="pow",
            requires_grad=self.requires_grad or other.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad_self = out.grad * other.data * (self.data ** (other.data - 1))
                while grad_self.ndim > self.data.ndim:
                    grad_self = grad_self.sum(axis=0)
                for i, dim in enumerate(self.data.shape):
                    if dim == 1:
                        grad_self = grad_self.sum(axis=i, keepdims=True)
                self.grad = grad_self if self.grad is None else self.grad + grad_self

            if other.requires_grad:
                grad_other = out.grad * (self.data ** other.data) * np.log(np.maximum(self.data, 1e-10))
                while grad_other.ndim > other.data.ndim:
                    grad_other = grad_other.sum(axis=0)
                for i, dim in enumerate(other.data.shape):
                    if dim == 1:
                        grad_other = grad_other.sum(axis=i, keepdims=True)
                other.grad = grad_other if other.grad is None else other.grad + grad_other

        out._backward = backward
        return out

    def __rpow__(self, other: Union[float, int]) -> "Tensor":
        """Right power."""
        return Tensor(other) ** self

    # ============== Matrix Operations ==============

    def matmul(self, other: "Tensor") -> "Tensor":
        """Matrix multiplication."""
        out = Tensor(
            self.data @ other.data,
            _children=(self, other),
            _op="matmul",
            requires_grad=self.requires_grad or other.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad_self = out.grad @ other.data.T
                self.grad = grad_self if self.grad is None else self.grad + grad_self
            if other.requires_grad:
                grad_other = self.data.T @ out.grad
                other.grad = grad_other if other.grad is None else other.grad + grad_other

        out._backward = backward
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        """Matrix multiplication operator."""
        return self.matmul(other)

    # ============== Reduction Operations ==============

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        """Sum reduction operation."""
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            _children=(self,),
            _op="sum",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad = out.grad
                if not keepdims and axis is not None:
                    if isinstance(axis, int):
                        grad = np.expand_dims(grad, axis=axis)
                    else:
                        for ax in sorted(axis):
                            grad = np.expand_dims(grad, axis=ax)
                grad = np.broadcast_to(grad, self.data.shape)
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        """Mean reduction operation."""
        out = Tensor(
            self.data.mean(axis=axis, keepdims=keepdims),
            _children=(self,),
            _op="mean",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad = out.grad
                if axis is None:
                    scale = 1.0 / self.data.size
                else:
                    if isinstance(axis, int):
                        axes = (axis,)
                    else:
                        axes = axis
                    scale = 1.0 / np.prod([self.data.shape[ax] for ax in axes])

                if not keepdims and axis is not None:
                    if isinstance(axis, int):
                        grad = np.expand_dims(grad, axis=axis)
                    else:
                        for ax in sorted(axis):
                            grad = np.expand_dims(grad, axis=ax)
                grad = np.broadcast_to(grad, self.data.shape) * scale
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    def max(self, axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        """Max reduction operation."""
        out = Tensor(
            self.data.max(axis=axis, keepdims=keepdims),
            _children=(self,),
            _op="max",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                if axis is None:
                    mask = (self.data == out.data).astype(np.float32)
                else:
                    out_expanded = np.expand_dims(out.data, axis=axis) if not keepdims else out.data
                    mask = (self.data == out_expanded).astype(np.float32)

                grad = out.grad
                if not keepdims and axis is not None:
                    grad = np.expand_dims(grad, axis=axis)

                grad = np.broadcast_to(grad, self.data.shape) * mask
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    # ============== Activation Functions ==============

    def relu(self) -> "Tensor":
        """ReLU activation: max(0, x)."""
        out = Tensor(
            np.maximum(0, self.data),
            _children=(self,),
            _op="relu",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad = out.grad * (self.data > 0).astype(np.float32)
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    def sigmoid(self) -> "Tensor":
        """Sigmoid activation: 1 / (1 + exp(-x))."""
        # Numerically stable sigmoid
        sig = 1.0 / (1.0 + np.exp(-np.clip(self.data, -500, 500)))
        out = Tensor(
            sig,
            _children=(self,),
            _op="sigmoid",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad = out.grad * (sig * (1 - sig))
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    def tanh(self) -> "Tensor":
        """Tanh activation."""
        t = np.tanh(self.data)
        out = Tensor(
            t,
            _children=(self,),
            _op="tanh",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad = out.grad * (1 - t ** 2)
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    def softmax(self, axis: int = -1) -> "Tensor":
        """Softmax activation."""
        # Numerically stable softmax
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        exp = np.exp(shifted)
        sm = exp / exp.sum(axis=axis, keepdims=True)

        out = Tensor(
            sm,
            _children=(self,),
            _op="softmax",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                jacobian_diag = sm * (1 - sm)
                grad = out.grad * jacobian_diag
                grad = grad - (grad.sum(axis=axis, keepdims=True) * sm)
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    # ============== Shape Operations ==============

    def reshape(self, shape: Tuple[int, ...]) -> "Tensor":
        """Reshape tensor."""
        out = Tensor(
            self.data.reshape(shape),
            _children=(self,),
            _op="reshape",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad = out.grad.reshape(self.data.shape)
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    def transpose(self, axes: Optional[Tuple[int, ...]] = None) -> "Tensor":
        """Transpose tensor."""
        out = Tensor(
            self.data.transpose(axes),
            _children=(self,),
            _op="transpose",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                if axes is None:
                    grad = out.grad.T
                else:
                    inv_axes = tuple(np.argsort(axes))
                    grad = out.grad.transpose(inv_axes)
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    @property
    def T(self) -> "Tensor":
        """Transpose (last two dimensions)."""
        return self.transpose()

    def flatten(self) -> "Tensor":
        """Flatten tensor."""
        return self.reshape(-1)

    def squeeze(self, axis: Optional[int] = None) -> "Tensor":
        """Remove axes of size 1."""
        out = Tensor(
            self.data.squeeze(axis=axis),
            _children=(self,),
            _op="squeeze",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad = out.grad.reshape(self.data.shape)
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    def unsqueeze(self, axis: int) -> "Tensor":
        """Add axis of size 1."""
        out = Tensor(
            np.expand_dims(self.data, axis=axis),
            _children=(self,),
            _op="unsqueeze",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad = np.squeeze(out.grad, axis=axis)
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out

    # ============== Backward Pass ==============

    def backward(self) -> None:
        """Compute gradients via backpropagation."""
        # Initialize gradient
        self.grad = np.ones_like(self.data)

        # Topological sort of computational graph
        visited = set()
        topo = []

        def build_topo(v):
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Backward pass
        for v in reversed(topo):
            v._backward()

    def zero_grad(self) -> None:
        """Reset gradients."""
        self.grad = None
        for child in self._children:
            child.zero_grad()

    # ============== Utility Methods ==============

    def detach(self) -> "Tensor":
        """Detach tensor from computational graph."""
        return Tensor(self.data.copy(), requires_grad=False)

    def item(self) -> Union[float, int]:
        """Return scalar value."""
        return self.data.item()

    def numpy(self) -> np.ndarray:
        """Convert to numpy array."""
        return self.data.copy()

    @staticmethod
    def zeros(shape: Tuple[int, ...], requires_grad: bool = False) -> "Tensor":
        """Create tensor filled with zeros."""
        return Tensor(np.zeros(shape, dtype=np.float32), requires_grad=requires_grad)

    @staticmethod
    def ones(shape: Tuple[int, ...], requires_grad: bool = False) -> "Tensor":
        """Create tensor filled with ones."""
        return Tensor(np.ones(shape, dtype=np.float32), requires_grad=requires_grad)

    @staticmethod
    def randn(shape: Tuple[int, ...], requires_grad: bool = False) -> "Tensor":
        """Create tensor with values from standard normal distribution."""
        return Tensor(
            np.random.randn(*shape).astype(np.float32),
            requires_grad=requires_grad
        )

    @staticmethod
    def uniform(shape: Tuple[int, ...], low: float = 0.0, high: float = 1.0, requires_grad: bool = False) -> "Tensor":
        """Create tensor with uniform random values."""
        return Tensor(
            np.random.uniform(low, high, shape).astype(np.float32),
            requires_grad=requires_grad
        )

    @staticmethod
    def arange(start: float, end: float, step: float = 1.0, requires_grad: bool = False) -> "Tensor":
        """Create tensor with evenly spaced values."""
        return Tensor(
            np.arange(start, end, step, dtype=np.float32),
            requires_grad=requires_grad
        )

    def __getitem__(self, key):
        """Indexing support."""
        out = Tensor(
            self.data[key],
            _children=(self,),
            _op="getitem",
            requires_grad=self.requires_grad
        )

        def backward():
            if self.requires_grad:
                grad = np.zeros_like(self.data)
                grad[key] = out.grad
                self.grad = grad if self.grad is None else self.grad + grad

        out._backward = backward
        return out
