# Quickstart Guide

Get up and running with the autograd library in 5 minutes.

## Installation

No external ML framework dependencies! You only need:
- NumPy
- Python 3.7+

```bash
pip install numpy
```

## Your First Gradient

```python
from tensor import Tensor

# Create variables
x = Tensor([2.0], requires_grad=True)
y = Tensor([3.0], requires_grad=True)

# Build computation
z = x * y + x**2

# Compute gradients
z.backward()

print(f"x.grad = {x.grad}")  # dz/dx = y + 2x = 3 + 4 = 7
print(f"y.grad = {y.grad}")  # dz/dy = x = 2
```

## Your First Neural Network

```python
import numpy as np
from tensor import Tensor
from layers import Module, Linear
from optimizers import Adam
from losses import MSELoss

# Define model
class SimpleModel(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = self.add(Linear(10, 32))
        self.fc2 = self.add(Linear(32, 1))
    
    def forward(self, x):
        x = self.fc1(x).relu()
        x = self.fc2(x)
        return x

# Create dummy data
X = np.random.randn(100, 10).astype(np.float32)
y = np.random.randn(100, 1).astype(np.float32)

# Setup
model = SimpleModel()
optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = MSELoss()

# Training loop
for epoch in range(50):
    # Forward
    y_pred = model(Tensor(X))
    loss = loss_fn(y_pred, Tensor(y))
    
    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")
```

## Classification Network

```python
import numpy as np
from tensor import Tensor
from layers import Module, Linear
from optimizers import Adam
from losses import CrossEntropyLoss, accuracy
from data import DataLoader, TensorDataset

# Model
class Classifier(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = self.add(Linear(20, 64))
        self.fc2 = self.add(Linear(64, 10))
    
    def forward(self, x):
        x = self.fc1(x).relu()
        x = self.fc2(x)
        return x

# Create data
X_train = np.random.randn(500, 20).astype(np.float32)
y_train = np.random.randint(0, 10, 500)

dataset = TensorDataset(X_train, y_train)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Setup
model = Classifier()
optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = CrossEntropyLoss()

# Train
for epoch in range(100):
    for batch_X, batch_y in loader:
        logits = model(batch_X)
        loss = loss_fn(logits, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        val_logits = model(Tensor(X_train[:50]))
        acc = accuracy(val_logits, Tensor(y_train[:50]))
        print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}, Acc = {acc:.4f}")
```

## Common Operations

### Creating Tensors

```python
from tensor import Tensor
import numpy as np

# From Python list
x = Tensor([1, 2, 3])

# From numpy array
x = Tensor(np.array([[1, 2], [3, 4]]))

# Special initializations
x = Tensor.zeros((3, 4))
x = Tensor.ones((3, 4))
x = Tensor.randn((3, 4))  # Normal distribution
x = Tensor.uniform((3, 4), low=0, high=1)  # Uniform distribution

# With gradient tracking
x = Tensor([1.0, 2.0], requires_grad=True)
```

### Arithmetic

```python
x = Tensor([1.0, 2.0])
y = Tensor([3.0, 4.0])

# Basic operations
z = x + y           # Addition
z = x - y           # Subtraction
z = x * y           # Multiplication
z = x / y           # Division
z = x ** 2          # Power
z = -x              # Negation

# Matrix operations
x = Tensor([[1, 2], [3, 4]])
y = Tensor([[5, 6], [7, 8]])
z = x @ y           # Matrix multiplication
```

### Activations

```python
x = Tensor([[-1.0, 2.0], [0.5, -3.0]])

# Common activations
y = x.relu()        # ReLU: max(0, x)
y = x.sigmoid()     # Sigmoid: 1/(1+exp(-x))
y = x.tanh()        # Tanh: tanh(x)
y = x.softmax(axis=1)  # Softmax

# Compositions
y = x.relu().sigmoid()
```

### Shape Operations

```python
x = Tensor([[1, 2, 3], [4, 5, 6]])

# Shape info
print(x.shape)      # (2, 3)
print(x.ndim)       # 2
print(x.size)       # 6

# Reshape
y = x.reshape((3, 2))      # (3, 2)
y = x.flatten()             # (6,)

# Transpose
y = x.T                     # Swap last 2 dims
y = x.transpose()           # Same as .T

# Expand/squeeze
y = x.unsqueeze(0)         # Add dimension
y = x.squeeze()             # Remove dimension of size 1
```

### Reductions

```python
x = Tensor([[1, 2], [3, 4]])

# Reduce all
y = x.sum()         # Sum all elements
y = x.mean()        # Mean of all elements
y = x.max()         # Max element

# Reduce along axis
y = x.sum(axis=0)   # Sum each column
y = x.mean(axis=1)  # Mean of each row

# With keepdims
y = x.sum(axis=0, keepdims=True)  # Shape (1, 2)
```

### Building Networks

```python
from layers import Module, Linear, Dropout

class MyNet(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = self.add(Linear(100, 64))
        self.dropout1 = self.add(Dropout(p=0.5))
        self.fc2 = self.add(Linear(64, 32))
        self.dropout2 = self.add(Dropout(p=0.5))
        self.fc3 = self.add(Linear(32, 10))
    
    def forward(self, x):
        x = self.fc1(x).relu()
        x = self.dropout1(x)
        x = self.fc2(x).relu()
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

model = MyNet()
model.set_train()   # Enable dropout
model.set_eval()    # Disable dropout
```

### Optimization

```python
from optimizers import Adam, SGD, RMSprop, StepLRScheduler

# Different optimizers
optimizer = Adam(model.parameters(), lr=0.001)
optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer = RMSprop(model.parameters(), lr=0.01)

# Learning rate scheduler
scheduler = StepLRScheduler(optimizer, step_size=10, gamma=0.1)

for epoch in range(100):
    train(model, optimizer)
    scheduler.step(epoch)  # Decay learning rate
```

### Loss Functions

```python
from losses import (
    MSELoss, CrossEntropyLoss, BCELoss,
    MAELoss, HuberLoss, KLDivLoss,
    accuracy
)

# Regression
mse_loss = MSELoss()
mae_loss = MAELoss()
huber_loss = HuberLoss(delta=1.0)

# Classification
ce_loss = CrossEntropyLoss()
bce_loss = BCELoss()

# Metrics
acc = accuracy(predictions, targets)
top5_acc = top_k_accuracy(predictions, targets, k=5)
```

### Data Loading

```python
from data import DataLoader, TensorDataset, train_test_split
import numpy as np

# Create dataset
X = np.random.randn(1000, 20)
y = np.random.randint(0, 5, 1000)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create dataloader
dataset = TensorDataset(X_train, y_train)
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    drop_last=False
)

# Iterate
for batch_X, batch_y in loader:
    print(batch_X.shape)  # (32, 20)
```

## Running Tests

```bash
python test_autograd.py
```

Expected output:
```
============================================================
Running Autograd Library Tests
============================================================

✓ Basic operations passed
✓ Backpropagation passed
✓ Matrix multiplication passed
...
============================================================
Results: 15 passed, 0 failed out of 15 tests
============================================================
```

## Running Examples

```bash
python examples.py
```

Runs complete training loops for:
- Linear regression
- Binary classification
- Multi-class classification
- Deep neural networks

## Next Steps

1. **Understand the core** - Read `tensor.py` to understand backprop
2. **Build a layer** - Try creating a custom layer in `layers.py`
3. **Implement an optimizer** - Add a new optimizer in `optimizers.py`
4. **Train on real data** - Modify examples to use real datasets
5. **Read the full README** - Deep dive into implementation details

## Troubleshooting

### Gradients are None
Make sure you set `requires_grad=True` on your input tensors and parameters.

### Loss is NaN
Check for numerical overflow (too large values) or underflow.

### Wrong gradients
Use numerical gradient checking:
```python
def check_gradients(model, x, y, eps=1e-5):
    """Verify analytical gradients against numerical gradients."""
    # Compute analytical gradients
    loss = model(x).sum()
    loss.backward()
    
    # Compute numerical gradients...
    # (See test_autograd.py for full implementation)
```

### Memory usage is high
Consider using smaller batch sizes or reduce the model size.

## Performance Tips

1. **Batch processing** - Use DataLoader with reasonable batch sizes
2. **Parameter initialization** - Proper initialization helps training
3. **Learning rate** - Start with 0.001 for Adam, 0.01 for SGD
4. **Batch normalization** - Speeds up convergence
5. **Early stopping** - Monitor validation loss and stop when it plateaus

## Common Patterns

### Training Loop
```python
for epoch in range(num_epochs):
    total_loss = 0
    for batch_X, batch_y in train_loader:
        pred = model(batch_X)
        loss = loss_fn(pred, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")
```

### Evaluation
```python
model.set_eval()
total_loss = 0
predictions = []

for batch_X, batch_y in test_loader:
    pred = model(batch_X)
    loss = loss_fn(pred, batch_y)
    total_loss += loss.item()
    predictions.append(pred.data)

avg_loss = total_loss / len(test_loader)
acc = accuracy(concatenate(predictions), test_targets)
```

## Extending the Library

### Add a Custom Layer
```python
from layers import Layer
from tensor import Tensor

class MyLayer(Layer):
    def __init__(self, ...):
        self.param = Tensor(..., requires_grad=True)
    
    def forward(self, x):
        # Your computation
        return result
    
    def parameters(self):
        return [self.param]
```

### Add a Custom Loss
```python
from losses import Loss

class MyLoss(Loss):
    def __call__(self, predictions, targets):
        # Compute loss
        return loss_tensor
```

## Resources

- **README.md** - Full documentation and deep dives
- **test_autograd.py** - See how to use the library and verify correctness
- **examples.py** - Complete training examples for various tasks

## Getting Help

Look at:
1. Docstrings in the code
2. Test cases in `test_autograd.py`
3. Examples in `examples.py`
4. Detailed README.md

---

Happy learning! 🚀
