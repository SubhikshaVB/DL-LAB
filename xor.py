import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# XOR dataset
X = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
])

y = np.array([[0], [1], [1], [0]])

# Initialize weights
np.random.seed(2)
W1 = np.random.uniform(-1, 1, (2, 2))   # Input → Hidden (2 neurons)
b1 = np.random.uniform(-1, 1, (1, 2))

W2 = np.random.uniform(-1, 1, (2, 1))   # Hidden → Output
b2 = np.random.uniform(-1, 1, (1, 1))

lr = 0.8
epochs = 5000

for epoch in range(epochs):
    # Forward
    hidden = sigmoid(np.dot(X, W1) + b1)
    output = sigmoid(np.dot(hidden, W2) + b2)

    # Error
    error = y - output

    # Backprop
    d_output = error * sigmoid_derivative(output)
    d_hidden = d_output.dot(W2.T) * sigmoid_derivative(hidden)

    # Update
    W2 += hidden.T.dot(d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr

    W1 += X.T.dot(d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

print("Final Output (XOR):")
print(output)