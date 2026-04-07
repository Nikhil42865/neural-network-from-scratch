import numpy as np
from nn import NeuralNetwork
from loss import mse

# XOR dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# Initialize model
model = NeuralNetwork()

# Training parameters
epochs = 100000
learning_rate = 0.5

# Training loop
for i in range(epochs):
    # Forward pass
    output = model.forward(X)

    # Compute loss
    loss = mse(y, output)

    # Backward pass + update
    model.backward(y, learning_rate)

    # Print loss
    if i % 10000 == 0:
        print(f"Iteration {i}, Loss: {loss:.6f}")

# Final predictions
print("\nFinal Predictions:")
print(model.forward(X))