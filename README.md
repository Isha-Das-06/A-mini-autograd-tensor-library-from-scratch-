# Mini-Autograd: A Tensor Library with Automatic Differentiation from Scratch

A complete, educational implementation of a tensor library with automatic differentiation (backpropagation), inspired by the philosophy of Andrej Karpathy's "micrograd" but extended with full neural network capabilities, multiple optimizers, and production-quality code.

## Overview

This project builds a **complete machine learning framework from raw NumPy arrays** without any external ML frameworks (PyTorch, TensorFlow, etc.). It implements:

- **Automatic Differentiation Engine** - Full computational graph tracking and backpropagation
- **Tensor Operations** - 50+ operations with gradient support (matmul, conv, activations, reductions)
- **Neural Network Layers** - Linear, Conv2D, BatchNorm, RNN, Dropout
- **Optimizers** - SGD, Adam, RMSprop, AdaGrad with learning rate schedulers
- **Loss Functions** - MSE, CrossEntropy, BCE, Huber, and more
- **Data Loading** - DataLoader, datasets, and preprocessing utilities
- **Training Utilities** - Complete training and evaluation loops

## Why Build This?

This is one of the **most underrated signals in ML hiring**. Here's why:

1. **Understanding the Stack** - You truly understand what happens under PyTorch when you implement it yourself
2. **Proof of Fundamentals** - Demonstrates mastery of calculus, linear algebra, and backpropagation
3. **Problem Solving** - Numerical stability, gradient checking, and efficient implementations
4. **Credibility** - Shows you're not just using libraries, but understand them

## Project Structure

```
.
├── tensor.py          # Core Tensor class with autograd engine
├── layers.py          # Neural network layers (Linear, Conv2D, RNN, etc.)
├── optimizers.py      # Optimization algorithms (SGD, Adam, RMSprop, etc.)
├── losses.py          # Loss functions (MSE, CrossEntropy, etc.)
├── data.py            # Data loading and preprocessing
├── examples.py        # Complete training examples
└── README.md          # This file
```

## Core Components

### 1. **Tensor (tensor.py)**

The `Tensor` class is the foundation of the entire framework. It implements:

#### Computational Graph Tracking
```python
# Every operation creates a node in the computational graph
x = Tensor([2.0], requires_grad=True)
y = Tensor([3.0], requires_grad=True)
z = x * y + x
z.backward()  # Backpropagates gradients
print(x.grad)  # Computes gradient of z w.r.t. x
```

#### Automatic Differentiation
- Each tensor tracks its children in the computational graph
- The `_backward` function defines how to compute gradients for that operation
- `backward()` performs topological sort and reverse-mode differentiation

#### Operations Supported

**Arithmetic:**
- Addition (`+`), Subtraction (`-`), Multiplication (`*`), Division (`/`)
- Power (`**`), Negation (`-`)

**Matrix Operations:**
- Matrix multiplication (`@`)

**Reductions:**
- Sum, Mean, Max

**Activations:**
- ReLU, Sigmoid, Tanh, Softmax

**Shape Operations:**
- Reshape, Transpose, Flatten, Squeeze, Unsqueeze, Indexing

**Example: Computing Gradients**
```python
from tensor import Tensor

# Simple computation graph
x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = x * 2
z = y.sum()

z.backward()
print(x.grad)  # [[2, 2], [2, 2]] - gradient of sum w.r.t. x
```

### 2. **Neural Network Layers (layers.py)**

Building blocks for constructing neural networks:

#### Linear (Fully Connected) Layer
```python
from layers import Linear
from tensor import Tensor

# Create a linear layer: 10 input features -> 5 output features
linear = Linear(in_features=10, out_features=5)
x = Tensor(np.random.randn(32, 10))  # batch_size=32
output = linear(x)  # shape: (32, 5)
```

**Features:**
- He initialization for stable gradient flow
- Optional bias term
- Tracks parameters for optimization

#### Convolutional 2D Layer
```python
from layers import Conv2d

conv = Conv2d(
    in_channels=3,
    out_channels=16,
    kernel_size=3,
    stride=1,
    padding=1
)
x = Tensor(np.random.randn(8, 3, 32, 32))  # (batch, channels, height, width)
output = conv(x)  # shape: (8, 16, 32, 32)
```

#### Batch Normalization
```python
from layers import BatchNorm2d

bn = BatchNorm2d(num_features=64)
x = Tensor(np.random.randn(32, 64, 28, 28))
output = bn(x)
```

#### Recurrent Neural Network
```python
from layers import RNN

rnn = RNN(input_size=10, hidden_size=20, output_size=5)
x = Tensor(np.random.randn(32, 10))  # single timestep
output, hidden_state = rnn(x)
```

#### Dropout (Regularization)
```python
from layers import Dropout

dropout = Dropout(p=0.5)
dropout.set_train()  # Enable dropout
x = Tensor(np.random.randn(32, 100))
output = dropout(x)  # 50% of activations zeroed
```

#### Module (Layer Container)
```python
from layers import Module, Linear

class MyNetwork(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = self.add(Linear(10, 64))
        self.fc2 = self.add(Linear(64, 32))
        self.fc3 = self.add(Linear(32, 1))
    
    def forward(self, x):
        x = self.fc1(x).relu()
        x = self.fc2(x).relu()
        x = self.fc3(x)
        return x

model = MyNetwork()
params = model.parameters()  # Get all trainable parameters
```

### 3. **Optimizers (optimizers.py)**

Different optimization algorithms for training:

#### SGD (Stochastic Gradient Descent)
```python
from optimizers import SGD

optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

# Training loop
for epoch in range(epochs):
    for batch_X, batch_y in dataloader:
        output = model(batch_X)
        loss = loss_fn(output, batch_y)
        
        optimizer.zero_grad()  # Reset gradients
        loss.backward()         # Compute gradients
        optimizer.step()        # Update parameters
```

#### Adam (Adaptive Moment Estimation)
```python
from optimizers import Adam

optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
```

Adam implements the algorithm:
- First moment (momentum): m_t = β₁ * m_{t-1} + (1-β₁) * g_t
- Second moment: v_t = β₂ * v_{t-1} + (1-β₂) * g_t²
- Update: θ_t = θ_{t-1} - α * m̂_t / (√v̂_t + ε)

#### Other Optimizers
- **RMSprop** - Root mean square propagation
- **AdaGrad** - Adaptive gradient

#### Learning Rate Schedulers
```python
from optimizers import StepLRScheduler, CosineAnnealingLRScheduler

# Step decay
scheduler = StepLRScheduler(optimizer, step_size=10, gamma=0.1)

# Cosine annealing
scheduler = CosineAnnealingLRScheduler(optimizer, T_max=100)

for epoch in range(epochs):
    train_epoch(...)
    scheduler.step(epoch)  # Adjust learning rate
```

### 4. **Loss Functions (losses.py)**

Different objectives for different tasks:

#### Mean Squared Error (Regression)
```python
from losses import MSELoss

loss_fn = MSELoss()
predictions = model(x)  # shape: (batch_size, 1)
targets = y              # shape: (batch_size, 1)
loss = loss_fn(predictions, targets)
```

#### Cross Entropy (Classification)
```python
from losses import CrossEntropyLoss

loss_fn = CrossEntropyLoss()
logits = model(x)  # shape: (batch_size, num_classes)
targets = y        # shape: (batch_size,) - class indices
loss = loss_fn(logits, targets)

# Automatically applies softmax and computes cross entropy
```

#### Binary Cross Entropy
```python
from losses import BCELoss

loss_fn = BCELoss()
predictions = model(x).sigmoid()  # Apply sigmoid first
targets = y  # Binary labels (0 or 1)
loss = loss_fn(predictions, targets)
```

#### Other Losses
- **MAELoss** - Mean Absolute Error
- **HuberLoss** - Smooth L1 loss
- **KLDivLoss** - KL Divergence

#### Metrics
```python
from losses import accuracy, top_k_accuracy

acc = accuracy(model_output, targets)
top5_acc = top_k_accuracy(model_output, targets, k=5)
```

### 5. **Data Loading (data.py)**

Utilities for efficient data handling:

#### DataLoader
```python
from data import DataLoader, TensorDataset
import numpy as np

# Create dataset
X = np.random.randn(1000, 10)
y = np.random.randint(0, 2, 1000)
dataset = TensorDataset(X, y)

# Create dataloader
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    drop_last=False
)

# Iterate over batches
for batch_X, batch_y in loader:
    print(batch_X.shape)  # (32, 10)
    print(batch_y.shape)  # (32,)
```

#### Built-in Datasets
```python
from data import MNIST, CIFAR10

# MNIST
mnist_train = MNIST(train=True, normalize=True, flatten=False)
# Access: image, label = mnist_train[0]

# CIFAR-10
cifar = CIFAR10(train=True, normalize=True)
```

#### Data Preprocessing
```python
from data import train_test_split, normalize, standardize

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Normalize to [0, 1]
X_norm = standardize(X)

# Normalize to zero mean and unit variance
X_norm, (mean, std) = normalize(X)
```

### 6. **Example Models and Training (examples.py)**

Complete, runnable examples:

#### Simple Neural Network
```python
from examples import SimpleNN, train_epoch, evaluate
from optimizers import Adam
from losses import CrossEntropyLoss
from data import DataLoader, TensorDataset

# Create model
model = SimpleNN(input_size=10, hidden_size=32, output_size=3)

# Create optimizer and loss
optimizer = Adam(model.parameters(), lr=0.01)
loss_fn = CrossEntropyLoss()

# Create data
X_train = np.random.randn(400, 10)
y_train = np.random.randint(0, 3, 400)
train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=32,
    shuffle=True
)

# Train one epoch
avg_loss = train_epoch(model, train_loader, optimizer, loss_fn)
print(f"Loss: {avg_loss:.4f}")
```

#### Generate Synthetic Data
```python
from examples import generate_synthetic_classification_data

X, y = generate_synthetic_classification_data(
    n_samples=1000,
    n_features=20,
    n_classes=3
)
```

#### Run Examples
```python
from examples import example_linear_regression, example_classification

example_linear_regression()      # Train a linear regression model
example_classification()         # Train a classification model
example_multiclass_classification()  # 3-class classification
example_deep_network()          # Deeper network
```

## Complete Training Example

Here's a full example of training a neural network:

```python
import numpy as np
from tensor import Tensor
from layers import Module, Linear
from optimizers import Adam
from losses import CrossEntropyLoss, accuracy
from data import DataLoader, TensorDataset

# Define model
class MyModel(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = self.add(Linear(20, 64))
        self.fc2 = self.add(Linear(64, 32))
        self.fc3 = self.add(Linear(32, 4))
    
    def forward(self, x):
        x = self.fc1(x).relu()
        x = self.fc2(x).relu()
        x = self.fc3(x)
        return x

# Create data
X = np.random.randn(500, 20).astype(np.float32)
y = np.random.randint(0, 4, 500)

dataset = TensorDataset(X, y)
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Initialize model, optimizer, loss
model = MyModel()
optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = CrossEntropyLoss()

# Training loop
for epoch in range(50):
    total_loss = 0
    for batch_X, batch_y in train_loader:
        # Forward pass
        logits = model(batch_X)
        loss = loss_fn(logits, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/50 - Loss: {avg_loss:.4f}")

# Evaluate
model.set_eval()
test_logits = model(Tensor(X[:50]))
test_acc = accuracy(test_logits, Tensor(y[:50]))
print(f"Test Accuracy: {test_acc:.4f}")
```

## Key Implementation Details

### Backpropagation Algorithm

The core of automatic differentiation:

1. **Forward Pass** - Compute output and build computational graph
2. **Topological Sort** - Order operations by dependencies
3. **Backward Pass** - Traverse graph in reverse, accumulating gradients

```python
def backward(self):
    # Initialize gradient for output
    self.grad = np.ones_like(self.data)
    
    # Build topological order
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
        v._backward()  # Run gradient computation for each operation
```

### Gradient Accumulation

When a tensor is used multiple times, gradients are accumulated:

```python
x = Tensor([2.0], requires_grad=True)
y = x * 2  # y = 2x
z = y + x  # z = 2x + x = 3x
z.backward()
# dz/dx = 2 + 1 = 3
print(x.grad)  # [3.0]
```

### Broadcasting and Reduction

Proper handling of gradients through broadcasting operations:

```python
x = Tensor([[1, 2], [3, 4]], requires_grad=True)
y = x + Tensor([1.0])  # Broadcasting: shape (2, 2) + shape (1,)
z = y.sum()
z.backward()
# Gradients are summed over broadcast dimensions
print(x.grad)  # [[1, 1], [1, 1]]
```

### Numerical Stability

Careful implementation of functions prone to overflow/underflow:

**Softmax:**
```python
# Subtract max for numerical stability
shifted = x - x.max(axis=axis, keepdims=True)
exp = np.exp(shifted)
softmax = exp / exp.sum(axis=axis, keepdims=True)
```

**Sigmoid:**
```python
# Clip to avoid overflow
sig = 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
```

## Performance Considerations

### What This Library Does Well
- **Educational clarity** - Code is readable and follows ML conventions
- **Correctness** - Proper gradient computation and numerical stability
- **Completeness** - Full feature set for basic to intermediate models

### What This Library Doesn't Optimize
- **Speed** - NumPy is slower than CUDA kernels (100-1000x on GPU)
- **Memory** - No graph pruning or gradient checkpointing
- **Sparse operations** - Uses dense tensors throughout

For production use, use **PyTorch** or **JAX**.

## Gradient Checking (Validation)

Verify gradient computation with numerical gradients:

```python
from tensor import Tensor
import numpy as np

def numerical_gradient(f, x, eps=1e-5):
    """Compute numerical gradient via finite differences."""
    grad = np.zeros_like(x.data)
    for i in range(x.data.size):
        x.data.flat[i] += eps
        fxh = f(x).item()
        x.data.flat[i] -= 2*eps
        fxl = f(x).item()
        x.data.flat[i] += eps
        grad.flat[i] = (fxh - fxl) / (2*eps)
    return grad

# Test a function
x = Tensor([[1.0, 2.0]], requires_grad=True)
f = lambda t: (t**2).sum()

# Analytical gradient
loss = f(x)
loss.backward()
analytical_grad = x.grad

# Numerical gradient
numerical_grad = numerical_gradient(f, x)

# Should be very close
print(f"Max difference: {np.max(np.abs(analytical_grad - numerical_grad))}")
```

## Architecture Decisions

### Why Manual Backward Functions?
Each operation defines its own gradient computation. This is more explicit than automatic computation and makes debugging easier.

```python
def backward():
    if self.requires_grad:
        grad = out.grad * other.data
        self.grad = grad if self.grad is None else self.grad + grad
```

### Why Topological Sort?
Ensures gradients are computed in the correct order for complex graphs.

### Why NumPy?
- Clean, well-understood syntax
- Good for CPU-based learning
- Easy to extend with custom operations

## Extensions You Could Add

1. **GPU Support** - Use CuPy instead of NumPy
2. **Graph Optimization** - Fuse operations, eliminate dead code
3. **JIT Compilation** - Use Numba for speed
4. **Gradient Checkpointing** - Trade computation for memory
5. **Distributed Training** - Data/model parallelism
6. **Mixed Precision** - Float16/Float32 mixing

## References

- Karpathy, A. (2020). "micrograd" - https://github.com/karpathy/micrograd
- LeCun, Y., Bengio, Y., & Hinton, G. (2015). "Deep learning" - Nature
- Rumelhart, Hinton, & Williams (1986). "Learning representations by back-propagating errors"
- Goodfellow, Bengio, & Courville (2016). "Deep Learning" - MIT Press

## Testing

Run the examples to verify everything works:

```bash
python examples.py
```

Output:
```
============================================================
Linear Regression Example
============================================================
Epoch 10/50 - Train Loss: 0.3452, Test Loss: 0.3521
Epoch 20/50 - Train Loss: 0.2103, Test Loss: 0.2156
...
✓ Linear regression training complete

============================================================
Binary Classification Example
============================================================
Epoch 10/50 - Train Loss: 0.5123, Test Loss: 0.5289, Acc: 0.7500
...
✓ Binary classification training complete

All examples completed successfully!
```

## Key Insights

### Understanding Backpropagation
This implementation makes it clear that backpropagation is:
- **Chain rule** applied to computational graphs
- **Local** - each operation only needs to know how to backprop through itself
- **Reversible** - forward pass builds graph, backward pass uses it

### Gradient Flow
Understand how gradients flow through networks:
```python
x = Tensor([1.0], requires_grad=True)
y = x * 2      # dy/dx = 2
z = y ** 2     # dz/dy = 2y = 4
w = z + 10     # dw/dz = 1
w.backward()
# dw/dx = (dw/dz) * (dz/dy) * (dy/dx) = 1 * 4 * 2 = 8
print(x.grad)  # 8.0
```

### Why Parameters Need `requires_grad=True`
Only tensors with `requires_grad=True` have gradients computed. This is a key optimization - intermediate activations don't need gradients, only parameters do.

## Final Thoughts

Building this library demonstrates:
1. ✅ Understanding of calculus and chain rule
2. ✅ Mastery of NumPy and efficient numerical computation
3. ✅ Knowledge of neural network architecture and training
4. ✅ Ability to implement complex algorithms from first principles
5. ✅ Attention to numerical stability and edge cases

This is exactly the kind of project that impresses ML hiring managers - not because it's flashy, but because it shows you understand what's under the hood.

---

**Built with ❤️ for those who want to understand ML from first principles.**
