"""
Unit tests for the autograd library.
Tests core functionality and numerical correctness.
"""

import numpy as np
from tensor import Tensor


def test_basic_operations():
    """Test basic arithmetic operations."""
    print("Testing basic operations...")

    # Addition
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = Tensor([3.0, 4.0], requires_grad=True)
    z = x + y
    assert np.allclose(z.data, [4.0, 6.0])

    # Multiplication
    x = Tensor([2.0], requires_grad=True)
    y = Tensor([3.0], requires_grad=True)
    z = x * y
    assert np.allclose(z.data, [6.0])

    # Power
    x = Tensor([2.0], requires_grad=True)
    z = x ** 3
    assert np.allclose(z.data, [8.0])

    print("[PASS] Basic operations passed")


def test_backpropagation():
    """Test gradient computation."""
    print("Testing backpropagation...")

    # Simple gradient
    x = Tensor([2.0], requires_grad=True)
    y = x * 3
    y.backward()
    assert np.allclose(x.grad, [3.0])

    # Chain rule
    x = Tensor([2.0], requires_grad=True)
    y = x * 2     # y = 2x
    z = y ** 2    # z = 4x^2
    z.backward()
    # dz/dx = 8x = 16
    assert np.allclose(x.grad, [16.0])

    # Multiple uses (gradient accumulation)
    x = Tensor([2.0], requires_grad=True)
    y = x * 2
    z = y + x
    w = z.sum()
    w.backward()
    # dw/dx = 2 + 1 = 3
    assert np.allclose(x.grad, [3.0])

    print("[PASS] Backpropagation passed")


def test_matmul():
    """Test matrix multiplication."""
    print("Testing matrix multiplication...")

    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
    z = x @ y

    expected = np.array([[1*5 + 2*7, 1*6 + 2*8], [3*5 + 4*7, 3*6 + 4*8]])
    assert np.allclose(z.data, expected)

    # Test gradients
    loss = z.sum()
    loss.backward()

    # x.grad should contain gradients from y
    assert x.grad is not None
    assert y.grad is not None

    print("[PASS] Matrix multiplication passed")


def test_reductions():
    """Test reduction operations."""
    print("Testing reductions...")

    # Sum
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y = x.sum()
    assert np.allclose(y.data, [10.0])
    y.backward()
    assert np.allclose(x.grad, np.ones((2, 2)))

    # Mean
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y = x.mean()
    assert np.allclose(y.data, [2.5])
    y.backward()
    assert np.allclose(x.grad, np.ones((2, 2)) / 4)

    # Max
    x = Tensor([[1.0, 5.0], [3.0, 2.0]], requires_grad=True)
    y = x.max()
    assert np.allclose(y.data, [5.0])

    print("[PASS] Reductions passed")


def test_activations():
    """Test activation functions."""
    print("Testing activations...")

    # ReLU
    x = Tensor([[-1.0, 2.0], [0.0, -3.0]], requires_grad=True)
    y = x.relu()
    assert np.allclose(y.data, [[0.0, 2.0], [0.0, 0.0]])

    y_sum = y.sum()
    y_sum.backward()
    expected_grad = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.allclose(x.grad, expected_grad)

    # Sigmoid
    x = Tensor([0.0], requires_grad=True)
    y = x.sigmoid()
    assert np.allclose(y.data, [0.5])  # sigmoid(0) = 0.5

    # Tanh
    x = Tensor([0.0], requires_grad=True)
    y = x.tanh()
    assert np.allclose(y.data, [0.0])  # tanh(0) = 0

    print("[PASS] Activations passed")


def test_softmax():
    """Test softmax."""
    print("Testing softmax...")

    x = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    y = x.softmax(axis=1)

    # Sum of softmax should be 1
    assert np.allclose(y.data.sum(), [1.0])

    # Each value should be between 0 and 1
    assert np.all(y.data >= 0) and np.all(y.data <= 1)

    # Loss gradient
    loss = y.sum()
    loss.backward()
    assert x.grad is not None

    print("[PASS] Softmax passed")


def test_reshape_transpose():
    """Test shape operations."""
    print("Testing shape operations...")

    # Reshape
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y = x.reshape((4,))
    assert np.allclose(y.data, [1.0, 2.0, 3.0, 4.0])

    y_sum = y.sum()
    y_sum.backward()
    assert np.allclose(x.grad, np.ones((2, 2)))

    # Transpose
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y = x.T
    assert np.allclose(y.data, [[1.0, 3.0], [2.0, 4.0]])

    print("[PASS] Shape operations passed")


def test_linear_layer():
    """Test linear layer."""
    print("Testing linear layer...")

    from layers import Linear

    # Create layer
    layer = Linear(in_features=3, out_features=2)
    x = Tensor(np.random.randn(4, 3).astype(np.float32))

    # Forward
    y = layer(x)
    assert y.shape == (4, 2)

    # Backward
    loss = y.sum()
    loss.backward()

    # Check parameters have gradients
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None

    print("[PASS] Linear layer passed")


def test_sgd_optimizer():
    """Test SGD optimizer."""
    print("Testing SGD optimizer...")

    from layers import Linear
    from optimizers import SGD

    layer = Linear(in_features=3, out_features=1)
    optimizer = SGD(layer.parameters(), lr=0.1)

    x = Tensor(np.random.randn(4, 3).astype(np.float32))
    y = layer(x)
    loss = y.sum()

    # Store initial weights
    w_before = layer.weight.data.copy()

    # Update
    loss.backward()
    optimizer.step()

    # Weights should have changed
    assert not np.allclose(layer.weight.data, w_before)

    print("[PASS] SGD optimizer passed")


def test_adam_optimizer():
    """Test Adam optimizer."""
    print("Testing Adam optimizer...")

    from layers import Linear
    from optimizers import Adam

    layer = Linear(in_features=3, out_features=1)
    optimizer = Adam(layer.parameters(), lr=0.001)

    x = Tensor(np.random.randn(4, 3).astype(np.float32))
    y = layer(x)
    loss = y.sum()

    # Store initial weights
    w_before = layer.weight.data.copy()

    # Update
    loss.backward()
    optimizer.step()

    # Weights should have changed
    assert not np.allclose(layer.weight.data, w_before)

    print("[PASS] Adam optimizer passed")


def test_mse_loss():
    """Test MSE loss."""
    print("Testing MSE loss...")

    from losses import MSELoss

    loss_fn = MSELoss()
    predictions = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    targets = Tensor([[1.5, 2.5], [3.5, 4.5]])

    loss = loss_fn(predictions, targets)

    # Loss should be positive
    assert loss.data > 0

    # Should have gradient
    loss.backward()
    assert predictions.grad is not None

    print("[PASS] MSE loss passed")


def test_numerical_stability():
    """Test numerical stability of implementations."""
    print("Testing numerical stability...")

    # Large values should not overflow
    x = Tensor([100.0], requires_grad=True)
    y = x.sigmoid()
    assert not np.isnan(y.data).any()
    assert not np.isinf(y.data).any()

    # Softmax with large values
    x = Tensor([[1000.0, 1001.0, 999.0]], requires_grad=True)
    y = x.softmax(axis=1)
    assert not np.isnan(y.data).any()
    assert np.allclose(y.data.sum(), 1.0)

    print("[PASS] Numerical stability passed")


def test_gradient_accumulation():
    """Test gradient accumulation with multiple uses."""
    print("Testing gradient accumulation...")

    x = Tensor([2.0], requires_grad=True)
    y = x * 3
    z = y + x
    w = z * 2

    w.backward()

    # dw/dx = (dw/dz) * (dz/dx) = 2 * (3 + 1) = 8
    assert np.allclose(x.grad, [8.0])

    print("[PASS] Gradient accumulation passed")


def test_broadcasting():
    """Test broadcasting in operations."""
    print("Testing broadcasting...")

    # Add scalar to matrix
    x = Tensor([[1.0, 2.0]], requires_grad=True)
    y = Tensor([1.0], requires_grad=True)
    z = x + y

    assert z.shape == (1, 2)

    loss = z.sum()
    loss.backward()

    # Gradient of y should be summed over dimensions
    assert y.grad.shape == (1,)

    print("[PASS] Broadcasting passed")


def test_zero_grad():
    """Test zero_grad functionality."""
    print("Testing zero_grad...")

    from layers import Linear

    layer = Linear(in_features=3, out_features=2)
    x = Tensor(np.random.randn(4, 3).astype(np.float32))
    y = layer(x)
    loss = y.sum()
    loss.backward()

    # Gradients should be non-zero
    assert layer.weight.grad is not None

    # Reset
    layer.zero_grad()

    # Gradients should be reset
    assert layer.weight.grad is None

    print("[PASS] zero_grad passed")


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*60)
    print("Running Autograd Library Tests")
    print("="*60 + "\n")

    tests = [
        test_basic_operations,
        test_backpropagation,
        test_matmul,
        test_reductions,
        test_activations,
        test_softmax,
        test_reshape_transpose,
        test_linear_layer,
        test_sgd_optimizer,
        test_adam_optimizer,
        test_mse_loss,
        test_numerical_stability,
        test_gradient_accumulation,
        test_broadcasting,
        test_zero_grad,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"[FAIL] {test.__name__} failed: {e}")
            failed += 1
        except Exception as e:
            print(f"[FAIL] {test.__name__} error: {e}")
            failed += 1

    print("\n" + "="*60)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("="*60 + "\n")

    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
