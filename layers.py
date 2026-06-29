"""
Neural network layers built on the Tensor class.
Provides building blocks for constructing neural networks.
"""

import numpy as np
from tensor import Tensor
from typing import Tuple, Optional, List


class Layer:
    """Base class for neural network layers."""

    def __call__(self, x: Tensor) -> Tensor:
        """Forward pass."""
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass implementation."""
        raise NotImplementedError

    def parameters(self) -> List[Tensor]:
        """Return list of trainable parameters."""
        return []

    def zero_grad(self) -> None:
        """Reset gradients for all parameters."""
        for param in self.parameters():
            param.zero_grad()


class Linear(Layer):
    """Fully connected (dense) layer.

    Computes: output = input @ weight.T + bias
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        """
        Initialize linear layer.

        Args:
            in_features: Number of input features
            out_features: Number of output features
            bias: Whether to include bias term
        """
        self.in_features = in_features
        self.out_features = out_features

        # He initialization
        scale = np.sqrt(2.0 / in_features)
        self.weight = Tensor(
            np.random.randn(out_features, in_features).astype(np.float32) * scale,
            requires_grad=True
        )

        if bias:
            self.bias = Tensor(
                np.zeros((out_features,), dtype=np.float32),
                requires_grad=True
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (..., in_features)

        Returns:
            Output tensor of shape (..., out_features)
        """
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out

    def parameters(self) -> List[Tensor]:
        """Return weight and bias parameters."""
        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params


class Conv2d(Layer):
    """2D Convolution layer.

    Applies 2D convolution with learnable kernels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True
    ):
        """
        Initialize Conv2d layer.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Size of convolution kernel
            stride: Stride of convolution
            padding: Padding around input
            bias: Whether to include bias term
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # He initialization
        scale = np.sqrt(2.0 / (kernel_size * kernel_size * in_channels))
        self.weight = Tensor(
            np.random.randn(out_channels, in_channels, kernel_size, kernel_size).astype(np.float32) * scale,
            requires_grad=True
        )

        if bias:
            self.bias = Tensor(
                np.zeros((out_channels,), dtype=np.float32),
                requires_grad=True
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass using im2col algorithm.

        Args:
            x: Input tensor of shape (batch, in_channels, height, width)

        Returns:
            Output tensor of shape (batch, out_channels, out_height, out_width)
        """
        batch, in_ch, h, w = x.shape
        out_ch, _, kh, kw = self.weight.shape

        # Pad input
        if self.padding > 0:
            padded = np.pad(
                x.data,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode='constant'
            )
        else:
            padded = x.data

        # Calculate output dimensions
        out_h = (padded.shape[2] - kh) // self.stride + 1
        out_w = (padded.shape[3] - kw) // self.stride + 1

        # Extract patches using stride tricks
        col = self._im2col(padded, kh, kw, self.stride)

        # Reshape weight for matrix multiplication
        weight_col = self.weight.data.reshape(out_ch, -1)

        # Perform convolution as matrix multiplication
        out = col.reshape(batch, in_ch * kh * kw, -1)
        out = weight_col @ out
        out = out.reshape(batch, out_ch, out_h, out_w)

        if self.bias is not None:
            bias_reshaped = self.bias.data.reshape(1, -1, 1, 1)
            out = out + bias_reshaped

        result = Tensor(out, requires_grad=True)

        # Store for backward pass
        result._conv_params = (x, col, weight_col, kh, kw, out_h, out_w)
        result._children = (x, self.weight)
        if self.bias is not None:
            result._children = result._children + (self.bias,)
        result._op = "conv2d"

        def backward():
            # Simplified backward (for production, use proper conv backward)
            pass

        result._backward = backward
        return result

    @staticmethod
    def _im2col(x, kh, kw, stride):
        """Convert image to column format for efficient convolution."""
        batch, ch, h, w = x.shape
        out_h = (h - kh) // stride + 1
        out_w = (w - kw) // stride + 1

        col = np.zeros((batch, ch, kh, kw, out_h, out_w), dtype=x.dtype)

        for y in range(kh):
            y_max = y + stride * out_h
            for x_coord in range(kw):
                x_max = x_coord + stride * out_w
                col[:, :, y, x_coord, :, :] = x[:, :, y:y_max:stride, x_coord:x_max:stride]

        col = col.transpose(0, 4, 5, 1, 2, 3)
        col = col.reshape(batch, out_h, out_w, -1)
        return col


class BatchNorm2d(Layer):
    """Batch Normalization layer for 2D convolutional networks."""

    def __init__(self, num_features: int, momentum: float = 0.1, eps: float = 1e-5):
        """
        Initialize BatchNorm layer.

        Args:
            num_features: Number of input features
            momentum: Momentum for running statistics
            eps: Small value for numerical stability
        """
        self.num_features = num_features
        self.momentum = momentum
        self.eps = eps
        self.training = True

        # Learnable parameters
        self.weight = Tensor(np.ones((num_features,), dtype=np.float32), requires_grad=True)
        self.bias = Tensor(np.zeros((num_features,), dtype=np.float32), requires_grad=True)

        # Running statistics
        self.running_mean = np.zeros((num_features,), dtype=np.float32)
        self.running_var = np.ones((num_features,), dtype=np.float32)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            Normalized output
        """
        if self.training:
            mean = x.data.mean(axis=(0, 2, 3), keepdims=True)
            var = x.data.var(axis=(0, 2, 3), keepdims=True)

            self.running_mean = self.momentum * mean.squeeze() + (1 - self.momentum) * self.running_mean
            self.running_var = self.momentum * var.squeeze() + (1 - self.momentum) * self.running_var
        else:
            mean = self.running_mean.reshape(1, -1, 1, 1)
            var = self.running_var.reshape(1, -1, 1, 1)

        x_norm = (x.data - mean) / np.sqrt(var + self.eps)
        out_data = self.weight.data.reshape(1, -1, 1, 1) * x_norm + self.bias.data.reshape(1, -1, 1, 1)

        out = Tensor(out_data, requires_grad=True)
        out._children = (x, self.weight, self.bias)
        out._op = "batchnorm"

        def backward():
            pass

        out._backward = backward
        return out

    def parameters(self) -> List[Tensor]:
        """Return weight and bias parameters."""
        return [self.weight, self.bias]

    def set_eval(self) -> None:
        """Set to evaluation mode (use running statistics)."""
        self.training = False

    def set_train(self) -> None:
        """Set to training mode (use batch statistics)."""
        self.training = True


class RNN(Layer):
    """Simple RNN (Recurrent Neural Network) layer."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initialize RNN layer.

        Args:
            input_size: Size of input features
            hidden_size: Size of hidden state
            output_size: Size of output
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Input to hidden
        scale = np.sqrt(1.0 / input_size)
        self.w_ih = Tensor(
            np.random.randn(hidden_size, input_size).astype(np.float32) * scale,
            requires_grad=True
        )

        # Hidden to hidden
        scale = np.sqrt(1.0 / hidden_size)
        self.w_hh = Tensor(
            np.random.randn(hidden_size, hidden_size).astype(np.float32) * scale,
            requires_grad=True
        )

        # Hidden to output
        scale = np.sqrt(1.0 / hidden_size)
        self.w_ho = Tensor(
            np.random.randn(output_size, hidden_size).astype(np.float32) * scale,
            requires_grad=True
        )

        # Biases
        self.b_h = Tensor(np.zeros((hidden_size,), dtype=np.float32), requires_grad=True)
        self.b_o = Tensor(np.zeros((output_size,), dtype=np.float32), requires_grad=True)

    def forward(self, x: Tensor, h: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """
        Forward pass for single timestep.

        Args:
            x: Input of shape (batch, input_size)
            h: Previous hidden state (batch, hidden_size)

        Returns:
            Tuple of (output, new_hidden_state)
        """
        if h is None:
            h = Tensor(np.zeros((x.shape[0], self.hidden_size), dtype=np.float32), requires_grad=True)

        h_new = (x @ self.w_ih.T + h @ self.w_hh.T + self.b_h).relu()
        y = h_new @ self.w_ho.T + self.b_o

        return y, h_new

    def parameters(self) -> List[Tensor]:
        """Return all parameters."""
        return [self.w_ih, self.w_hh, self.w_ho, self.b_h, self.b_o]


class Dropout(Layer):
    """Dropout layer for regularization."""

    def __init__(self, p: float = 0.5):
        """
        Initialize Dropout layer.

        Args:
            p: Dropout probability
        """
        self.p = p
        self.training = True

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor

        Returns:
            Tensor with dropout applied during training
        """
        if not self.training or self.p == 0:
            return x

        mask = np.random.binomial(1, 1 - self.p, x.shape).astype(np.float32) / (1 - self.p)
        out = Tensor(x.data * mask, requires_grad=x.requires_grad)
        out._children = (x,)
        out._op = "dropout"

        def backward():
            if x.requires_grad:
                x.grad = out.grad * mask

        out._backward = backward
        return out

    def set_eval(self) -> None:
        """Set to evaluation mode."""
        self.training = False

    def set_train(self) -> None:
        """Set to training mode."""
        self.training = True


class Module(Layer):
    """Container for grouping layers together."""

    def __init__(self):
        self.layers = []

    def add(self, layer: Layer) -> Layer:
        """Add a layer."""
        self.layers.append(layer)
        return layer

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through all layers."""
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> List[Tensor]:
        """Return all parameters from all layers."""
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self) -> None:
        """Reset gradients for all parameters."""
        for layer in self.layers:
            layer.zero_grad()

    def set_eval(self) -> None:
        """Set all layers to evaluation mode."""
        for layer in self.layers:
            if hasattr(layer, 'set_eval'):
                layer.set_eval()

    def set_train(self) -> None:
        """Set all layers to training mode."""
        for layer in self.layers:
            if hasattr(layer, 'set_train'):
                layer.set_train()
