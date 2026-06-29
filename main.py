"""
Main entry point demonstrating the complete autograd library.
Run this to see the library in action.
"""

import numpy as np
from tensor import Tensor
from layers import Module, Linear
from optimizers import Adam, SGD
from losses import CrossEntropyLoss, MSELoss, accuracy
from data import DataLoader, TensorDataset
from examples import (
    example_linear_regression,
    example_classification,
    example_multiclass_classification,
    example_deep_network
)


def demo_basic_autograd():
    """Demonstrate basic automatic differentiation."""
    print("\n" + "="*70)
    print("DEMO 1: Basic Automatic Differentiation")
    print("="*70)

    print("\n1. Simple gradient computation:")
    x = Tensor([3.0], requires_grad=True)
    y = x ** 2
    print(f"   x = {x.data}")
    print(f"   y = x^2 = {y.data}")
    y.backward()
    print(f"   dy/dx = {x.grad} (expected: [6.0])")

    print("\n2. Chain rule with multiple operations:")
    x = Tensor([2.0], requires_grad=True)
    y = x * 3        # y = 3x
    z = y ** 2       # z = 9x^2
    z.backward()
    print(f"   x = {x.data}")
    print(f"   z = (3x)^2 = {z.data}")
    print(f"   dz/dx = {x.grad} (expected: [36.0])")

    print("\n3. Gradient accumulation:")
    x = Tensor([1.0], requires_grad=True)
    y = x * 2
    z = y + x       # Multiple uses of x
    w = z.sum()
    w.backward()
    print(f"   x = {x.data}")
    print(f"   w = (2x) + x = 3x = {w.data}")
    print(f"   dw/dx = {x.grad} (expected: [3.0])")


def demo_neural_network():
    """Demonstrate training a neural network."""
    print("\n" + "="*70)
    print("DEMO 2: Training a Neural Network from Scratch")
    print("="*70)

    # Create a simple dataset
    np.random.seed(42)
    n_samples = 200
    n_features = 10
    n_classes = 3

    X = np.random.randn(n_samples, n_features).astype(np.float32)
    y = np.random.randint(0, n_classes, n_samples)

    # Make classes somewhat separable
    for c in range(n_classes):
        X[y == c] += c * 0.5

    # Define model
    class SimpleNN(Module):
        def __init__(self):
            super().__init__()
            self.fc1 = self.add(Linear(n_features, 32))
            self.fc2 = self.add(Linear(32, 16))
            self.fc3 = self.add(Linear(16, n_classes))

        def forward(self, x):
            x = self.fc1(x).relu()
            x = self.fc2(x).relu()
            x = self.fc3(x)
            return x

    # Setup
    model = SimpleNN()
    optimizer = Adam(model.parameters(), lr=0.01)
    loss_fn = CrossEntropyLoss()

    # Create dataloader
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Training
    print(f"\nTraining on {n_samples} samples ({n_features} features, {n_classes} classes)")
    print("Epoch | Loss     | Accuracy")
    print("------|----------|----------")

    for epoch in range(50):
        total_loss = 0
        batch_count = 0

        for batch_X, batch_y in loader:
            logits = model(batch_X)
            loss = loss_fn(logits, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1

        avg_loss = total_loss / batch_count

        if (epoch + 1) % 10 == 0:
            # Compute accuracy on training set
            all_logits = model(Tensor(X))
            acc = accuracy(all_logits, Tensor(y))
            print(f"{epoch+1:5d} | {avg_loss:8.4f} | {acc:8.4f}")

    print("\n[OK] Neural network training complete")


def demo_matrix_operations():
    """Demonstrate matrix operations."""
    print("\n" + "="*70)
    print("DEMO 3: Matrix Operations and Backpropagation")
    print("="*70)

    print("\n1. Matrix multiplication:")
    A = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    B = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
    C = A @ B
    print(f"   A @ B =")
    print(f"   {C.data}")
    loss = C.sum()
    loss.backward()
    print(f"   Gradient computed. A.grad shape: {A.grad.shape}")

    print("\n2. Activation functions:")
    x = Tensor([[-2.0, 0.0, 2.0]], requires_grad=True)
    y_relu = x.relu()
    y_sigmoid = x.sigmoid()
    y_tanh = x.tanh()
    print(f"   Input: {x.data}")
    print(f"   ReLU:  {y_relu.data}")
    print(f"   Sigmoid: {y_sigmoid.data}")
    print(f"   Tanh:  {y_tanh.data}")

    print("\n3. Softmax:")
    x = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    y = x.softmax(axis=1)
    print(f"   Input: {x.data}")
    print(f"   Softmax: {y.data}")
    print(f"   Sum: {y.data.sum()} (should be 1.0)")

    print("\n4. Reductions:")
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    print(f"   Input:")
    print(f"   {x.data}")
    print(f"   Sum: {x.sum().data}")
    print(f"   Mean: {x.mean().data}")
    print(f"   Max: {x.max().data}")


def demo_layer_architecture():
    """Demonstrate flexible layer architecture."""
    print("\n" + "="*70)
    print("DEMO 4: Flexible Neural Network Architecture")
    print("="*70)

    # Create a custom architecture
    class ResidualBlock(Module):
        def __init__(self, dim):
            super().__init__()
            self.fc1 = self.add(Linear(dim, dim))
            self.fc2 = self.add(Linear(dim, dim))

        def forward(self, x):
            residual = x
            x = self.fc1(x).relu()
            x = self.fc2(x)
            return x + residual  # Skip connection

    class ResNet(Module):
        def __init__(self, input_dim, hidden_dim, output_dim, num_blocks):
            super().__init__()
            self.input_proj = self.add(Linear(input_dim, hidden_dim))
            self.blocks = [self.add(ResidualBlock(hidden_dim)) for _ in range(num_blocks)]
            self.output_proj = self.add(Linear(hidden_dim, output_dim))

        def forward(self, x):
            x = self.input_proj(x).relu()
            for block in self.blocks:
                x = block(x).relu()
            x = self.output_proj(x)
            return x

    print("\nCreating ResNet with residual blocks:")
    model = ResNet(input_dim=10, hidden_dim=32, output_dim=5, num_blocks=3)

    # Count parameters
    total_params = sum(np.prod(p.shape) for p in model.parameters())
    print(f"Total parameters: {total_params}")

    # Forward pass
    x = Tensor(np.random.randn(4, 10).astype(np.float32))
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")

    # Compute loss and backward
    loss = y.sum()
    loss.backward()
    print(f"[OK] Forward and backward pass successful")


def demo_optimizers_comparison():
    """Compare different optimizers."""
    print("\n" + "="*70)
    print("DEMO 5: Comparing Different Optimizers")
    print("="*70)

    np.random.seed(42)
    X = np.random.randn(100, 5).astype(np.float32)
    y = np.random.randn(100, 1).astype(np.float32)

    loss_fn = MSELoss()
    optimizers_config = [
        ("SGD (lr=0.1)", SGD, {"lr": 0.1}),
        ("SGD + Momentum", SGD, {"lr": 0.1, "momentum": 0.9}),
        ("Adam (lr=0.01)", Adam, {"lr": 0.01}),
    ]

    for opt_name, opt_class, opt_kwargs in optimizers_config:
        print(f"\n{opt_name}:")
        model = Linear(5, 1)
        optimizer = opt_class(model.parameters(), **opt_kwargs)

        losses = []
        for epoch in range(50):
            y_pred = model(Tensor(X))
            loss = loss_fn(y_pred, Tensor(y))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if epoch % 10 == 0:
                losses.append(loss.item())

        for i, l in enumerate(losses):
            print(f"   Epoch {i*10}: Loss = {l:.4f}")


def main():
    """Run all demonstrations."""
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  MINI-AUTOGRAD LIBRARY DEMONSTRATION".center(68) + "█")
    print("█" + "  Building ML from First Principles".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)

    try:
        # Run demos
        demo_basic_autograd()
        demo_neural_network()
        demo_matrix_operations()
        demo_layer_architecture()
        demo_optimizers_comparison()

        # Run full examples
        print("\n" + "="*70)
        print("Running Complete Training Examples")
        print("="*70)
        example_linear_regression()
        example_classification()
        example_multiclass_classification()
        example_deep_network()

        # Summary
        print("\n" + "█"*70)
        print("█" + " "*68 + "█")
        print("█" + "  [OK] All demonstrations completed successfully!".center(68) + "█")
        print("█" + " "*68 + "█")
        print("█"*70)
        print("\nYou've just witnessed:")
        print("  [OK] Automatic differentiation with backpropagation")
        print("  [OK] Neural network training from scratch")
        print("  [OK] Matrix operations and activations")
        print("  [OK] Custom architectures with skip connections")
        print("  [OK] Multiple optimization algorithms")
        print("  [OK] Complete regression and classification pipelines")
        print("\nRead README.md for detailed documentation and architecture details.")
        print("Read QUICKSTART.md for API reference and common patterns.")
        print("\n")

    except Exception as e:
        print(f"\n[FAILED] Error during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
