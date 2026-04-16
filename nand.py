import numpy as np

# Sigmoid activation
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Input dataset (NAND)
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Output (NAND)
y = np.array([[1], [1], [1], [0]])

# Initialize weights in range [-0.5, 0.5]
np.random.seed(1)
W1 = np.random.uniform(-0.5, 0.5, (2, 1))   # Input → Hidden
b1 = np.random.uniform(-0.5, 0.5, (1, 1))

W2 = np.random.uniform(-0.5, 0.5, (1, 1))   # Hidden → Output
b2 = np.random.uniform(-0.5, 0.5, (1, 1))

lr = 0.4
epochs = 5000

for epoch in range(epochs):
    # Forward propagation
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, W2) + b2
    output = sigmoid(final_input)

    # Error
    error = y - output

    # Backpropagation
    d_output = error * sigmoid_derivative(output)

    hidden_error = d_output.dot(W2.T)
    d_hidden = hidden_error * sigmoid_derivative(hidden_output)

    # Update weights
    W2 += hidden_output.T.dot(d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr

    W1 += X.T.dot(d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

# Output
print("Final Output (NAND):")
print(output)