"""
Example models and training scripts demonstrating the autograd library.
"""

import numpy as np
from tensor import Tensor
from layers import Linear, Module, RNN
from optimizers import Adam, SGD
from losses import MSELoss, CrossEntropyLoss, accuracy
from data import DataLoader, TensorDataset
from typing import Tuple


class SimpleNN(Module):
    """Simple 2-layer neural network."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """Initialize SimpleNN."""
        super().__init__()
        self.fc1 = self.add(Linear(input_size, hidden_size))
        self.fc2 = self.add(Linear(hidden_size, output_size))

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        x = self.fc1(x).relu()
        x = self.fc2(x)
        return x


class DeepNN(Module):
    """Deeper neural network (4 layers)."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """Initialize DeepNN."""
        super().__init__()
        self.fc1 = self.add(Linear(input_size, hidden_size))
        self.fc2 = self.add(Linear(hidden_size, hidden_size))
        self.fc3 = self.add(Linear(hidden_size, hidden_size))
        self.fc4 = self.add(Linear(hidden_size, output_size))

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        x = self.fc1(x).relu()
        x = self.fc2(x).relu()
        x = self.fc3(x).relu()
        x = self.fc4(x)
        return x


class LinearRegressor(Module):
    """Linear regression model."""

    def __init__(self, input_size: int):
        """Initialize LinearRegressor."""
        super().__init__()
        self.fc = self.add(Linear(input_size, 1))

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        return self.fc(x)


class LogisticRegressor(Module):
    """Logistic regression model for binary classification."""

    def __init__(self, input_size: int):
        """Initialize LogisticRegressor."""
        super().__init__()
        self.fc = self.add(Linear(input_size, 1))

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        logits = self.fc(x)
        return logits.sigmoid()


class SimpleRNN(Module):
    """Simple RNN for sequence modeling."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """Initialize SimpleRNN."""
        super().__init__()
        self.rnn = RNN(input_size, hidden_size, output_size)
        self.hidden_size = hidden_size

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass for sequence.

        Args:
            x: Input of shape (seq_len, batch_size, input_size)

        Returns:
            Output of shape (seq_len, batch_size, output_size)
        """
        seq_len = x.shape[0]
        batch_size = x.shape[1]
        outputs = []
        h = None

        for t in range(seq_len):
            y, h = self.rnn(x[t], h)
            outputs.append(y)

        return Tensor(np.stack(outputs))

    def parameters(self):
        """Return all parameters."""
        return self.rnn.parameters()


def train_epoch(
    model: Module,
    train_loader: DataLoader,
    optimizer,
    loss_fn,
    device: str = 'cpu'
) -> float:
    """
    Train model for one epoch.

    Args:
        model: Model instance
        train_loader: Training data loader
        optimizer: Optimizer instance
        loss_fn: Loss function
        device: Device to train on (not used in this implementation)

    Returns:
        Average loss for the epoch
    """
    total_loss = 0.0
    num_batches = 0

    for batch_X, batch_y in train_loader:
        # Forward pass
        logits = model(batch_X)
        loss = loss_fn(logits, batch_y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def evaluate(
    model: Module,
    test_loader: DataLoader,
    loss_fn,
    device: str = 'cpu'
) -> Tuple[float, float]:
    """
    Evaluate model on test set.

    Args:
        model: Model instance
        test_loader: Test data loader
        loss_fn: Loss function
        device: Device to evaluate on

    Returns:
        Tuple of (average_loss, accuracy)
    """
    total_loss = 0.0
    num_batches = 0
    all_preds = []
    all_targets = []

    for batch_X, batch_y in test_loader:
        logits = model(batch_X)
        loss = loss_fn(logits, batch_y)

        total_loss += loss.item()
        num_batches += 1

        all_preds.append(logits.data)
        all_targets.append(batch_y.data)

    avg_loss = total_loss / num_batches

    # Compute accuracy for classification tasks
    try:
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        pred_tensor = Tensor(all_preds)
        target_tensor = Tensor(all_targets)
        acc = accuracy(pred_tensor, target_tensor)
    except:
        acc = 0.0

    return avg_loss, acc


def generate_synthetic_regression_data(
    n_samples: int = 100,
    n_features: int = 10,
    noise: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic regression data.

    Args:
        n_samples: Number of samples
        n_features: Number of features
        noise: Noise level

    Returns:
        Tuple of (X, y)
    """
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    true_weights = np.random.randn(n_features, 1)
    y = X @ true_weights + np.random.randn(n_samples, 1) * noise
    return X, y.squeeze()


def generate_synthetic_classification_data(
    n_samples: int = 200,
    n_features: int = 10,
    n_classes: int = 2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic classification data.

    Args:
        n_samples: Number of samples
        n_features: Number of features
        n_classes: Number of classes
        random_state: Random seed

    Returns:
        Tuple of (X, y)
    """
    np.random.seed(random_state)
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    y = np.random.randint(0, n_classes, n_samples).astype(np.int32)

    # Make classes linearly separable
    for c in range(n_classes):
        X[y == c] += c * 0.5

    return X, y


def example_linear_regression():
    """Example: Linear regression."""
    print("=" * 60)
    print("Linear Regression Example")
    print("=" * 60)

    # Generate data
    X, y = generate_synthetic_regression_data(n_samples=200, n_features=5)
    X_train, X_test = X[:160], X[160:]
    y_train, y_test = y[:160], y[160:]

    # Create dataset and loader
    train_dataset = TensorDataset(X_train, y_train.reshape(-1, 1))
    test_dataset = TensorDataset(X_test, y_test.reshape(-1, 1))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # Create model
    model = LinearRegressor(input_size=5)
    optimizer = Adam(model.parameters(), lr=0.01)
    loss_fn = MSELoss()

    # Train
    epochs = 50
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn)
        test_loss, _ = evaluate(model, test_loader, loss_fn)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")

    print("[OK] Linear regression training complete\n")


def example_classification():
    """Example: Binary classification."""
    print("=" * 60)
    print("Binary Classification Example")
    print("=" * 60)

    # Generate data
    X, y = generate_synthetic_classification_data(n_samples=400, n_features=10, n_classes=2)
    X_train, X_test = X[:320], X[320:]
    y_train, y_test = y[:320], y[320:]

    # Create dataset and loader
    train_dataset = TensorDataset(X_train, y_train.reshape(-1, 1))
    test_dataset = TensorDataset(X_test, y_test.reshape(-1, 1))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # Create model
    model = LogisticRegressor(input_size=10)
    optimizer = Adam(model.parameters(), lr=0.01)
    loss_fn = MSELoss()

    # Train
    epochs = 50
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn)
        test_loss, acc = evaluate(model, test_loader, loss_fn)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Acc: {acc:.4f}")

    print("[OK] Binary classification training complete\n")


def example_multiclass_classification():
    """Example: Multi-class classification."""
    print("=" * 60)
    print("Multi-class Classification Example")
    print("=" * 60)

    # Generate data
    X, y = generate_synthetic_classification_data(n_samples=600, n_features=15, n_classes=3)
    X_train, X_test = X[:480], X[480:]
    y_train, y_test = y[:480], y[480:]

    # Create dataset and loader
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # Create model
    model = SimpleNN(input_size=15, hidden_size=32, output_size=3)
    optimizer = Adam(model.parameters(), lr=0.01)
    loss_fn = CrossEntropyLoss()

    # Train
    epochs = 50
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn)
        test_loss, acc = evaluate(model, test_loader, loss_fn)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Acc: {acc:.4f}")

    print("[OK] Multi-class classification training complete\n")


def example_deep_network():
    """Example: Deep neural network."""
    print("=" * 60)
    print("Deep Neural Network Example")
    print("=" * 60)

    # Generate data
    X, y = generate_synthetic_classification_data(n_samples=500, n_features=20, n_classes=4)
    X_train, X_test = X[:400], X[400:]
    y_train, y_test = y[:400], y[400:]

    # Create dataset and loader
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # Create model
    model = DeepNN(input_size=20, hidden_size=64, output_size=4)
    optimizer = Adam(model.parameters(), lr=0.001)
    loss_fn = CrossEntropyLoss()

    # Train
    epochs = 100
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn)
        test_loss, acc = evaluate(model, test_loader, loss_fn)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Acc: {acc:.4f}")

    print("[OK] Deep network training complete\n")


if __name__ == '__main__':
    example_linear_regression()
    example_classification()
    example_multiclass_classification()
    example_deep_network()
    print("All examples completed successfully!")
