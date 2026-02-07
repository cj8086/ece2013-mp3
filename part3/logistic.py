import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logistic(X, y):
    """
    LR Logistic Regression.

    INPUT:  X: training sample features, P-by-N matrix.
            y: training sample labels, 1-by-N row vector.

    OUTPUT: w: learned parameters, (P+1)-by-1 column vector.
    """
    P, N = X.shape
    w = np.zeros((P + 1, 1))
    # begin answer
    # Use gradient descent on the squared error between labels and sigmoid outputs.
    X_aug = np.vstack((np.ones((1, N)), X))  # prepend bias row
    lr = 0.05
    max_iter = 10000
    tol = 1e-6

    for _ in range(max_iter):
        z = np.matmul(w.T, X_aug)  # shape: 1 x N
        pred = sigmoid(z)  # predicted probabilities
        error = pred - y  # difference to targets
        grad = np.matmul(X_aug, (2 * error * pred * (1 - pred)).T) / N

        if np.linalg.norm(grad) < tol:
            break

        w -= lr * grad
    # end answer

    return w
