import numpy as np

# Training samples
X = np.array([
    [1, 1, 1, 0],
    [0, 0, 1, 1],
    [1, 0, 0, 1],
    [0, 0, 1, 0]
])

# Initial weights (2 neurons)
W = np.array([
    [0.2, 0.8, 0.5, 0.1],
    [0.3, 0.5, 0.4, 0.6]
])

lr = 0.6
epochs = 1   # as per your manual iteration

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}")
    for i, x in enumerate(X):
        # Compute Euclidean distance
        distances = np.linalg.norm(W - x, axis=1)

        # Winner neuron
        winner = np.argmin(distances)

        print(f"Input {x} → Winner: Unit {winner+1}")

        # Update weights
        W[winner] = W[winner] + lr * (x - W[winner])

        print("Updated Weights:\n", W)

print("\nFinal Weights:\n", W)