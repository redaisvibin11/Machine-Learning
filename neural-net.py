import numpy as np

X = np.array([[0.2, 0.3], [0.9, 0.4], [0.1, 0.2], [0.8, 0.7]])
y = np.array([[0.0], [1.0], [0.0], [1.0]])

W1 = np.random.rand(2, 3) * 0.2
b1 = np.zeros((1, 3))
W2 = np.random.rand(3, 1) * 0.2
b2 = np.zeros((1, 1))

lr = 0.1
n = len(X)
for steps in range(500):
    z = X @ W1 + b1
    h = np.tanh(z)
    pred = h @ W2 + b2

    error = pred - y
    loss = np.mean(error**2)

    dpred = (2.0 / n) * error
    dW2 = h.T @ dpred
    db2 = np.sum(dpred, axis=0, keepdims=True)

    dh = dpred @ W2.T
    dz = dh * (1.0 - h**2)

    dW1 = X.T @ dz
    db1 = np.sum(dz, axis=0, keepdims=True)

    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1
    if (steps + 1) % 100 == 0:
        print(f"Steps {steps + 1}, Loss: {loss:.4f}")
print("\nFinal Predictions\n", pred)
print("Targets\n ", y)
