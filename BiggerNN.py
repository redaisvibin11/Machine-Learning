import numpy as np

rng = np.random.default_rng(42)

N = 120
X = rng.uniform(0.0, 1.0, size=(N, 2))
clean_y = ((X[:, 0] + X[:, 1]) > 1.0).astype(float).reshape(-1, 1)
flip_mask = rng.random(size=(N, 1)) < 0.05
y = np.where(flip_mask, 1.0 - clean_y, clean_y)

X_train, y_train = X[:96], y[:96]
X_test, y_test = X[96:], y[96:]

hidden_dim = 6
W1 = rng.normal(0.0, 0.3, size=(2, hidden_dim))
b1 = np.zeros((1, hidden_dim))
W2 = rng.normal(0.0, 0.3, size=(hidden_dim, 1))
b2 = np.zeros((1, 1))

lr = 0.1
n_train = len(X_train)

for steps in range(1000):
    z1 = X_train @ W1 + b1
    h = np.tanh(z1)
    pred = h @ W2 + b2
    error = pred - y_train
    loss = np.mean(error**2)

    dpred = (2.0 / n_train) * error
    dW2 = h.T @ dpred
    db2 = np.sum(dpred, axis=0, keepdims=True)

    dh = dpred @ W2.T
    dz1 = dh * (1.0 - h**2)

    dW1 = X_train.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)
    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1
    if (steps + 1) % 200 == 0:
        print(f"Step {steps + 1:04d} | loss: {loss:.4f}")

z1_test = X_test @ W1 + b1
h_test = np.tanh(z1_test)
pred_test = h_test @ W2 + b2

test_preds_binary = (pred_test >= 0.5).astype(float)
accuracy = np.mean(test_preds_binary == y_test) * 100
print(f"Test accuracy: {accuracy:.1f}%")
