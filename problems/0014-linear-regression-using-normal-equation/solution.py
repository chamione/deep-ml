import numpy as np
def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]:
    # Your code here, make sure to round

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)

    # Normal equation
    theta = np.linalg.inv(X.T @ X) @ X.T @ y

    # Round to 4 decimal places
    return np.round(theta, 4).tolist()
