import numpy as np

def linear_regression_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    iterations: int
) -> np.ndarray:
    """
    Perform linear regression using batch gradient descent.

    Args:
        X: Feature matrix of shape (m, n), including a column of ones for the intercept.
        y: Target vector of shape (m,).
        alpha: Learning rate.
        iterations: Number of gradient descent iterations.

    Returns:
        Learned weights as a 1D NumPy array of shape (n,).
    """
    m, n = X.shape
    y = y.reshape(-1, 1)          # shape (m, 1)
    theta = np.zeros((n, 1))      # initialize weights to zero

    for _ in range(iterations):
        predictions = X @ theta              # shape (m, 1)
        errors = predictions - y             # shape (m, 1)
        gradient = (1 / m) * (X.T @ errors)  # shape (n, 1)
        theta -= alpha * gradient

    return theta.flatten()