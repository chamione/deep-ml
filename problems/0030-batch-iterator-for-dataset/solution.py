import numpy as np


def batch_iterator(X, y=None, batch_size=64):
    """
    Batch iterator for a dataset represented as numpy arrays.

    Args:
        X: array of shape (n_samples, n_features)
        y: Optional array of shape (n_samples,)
        batch_size: Number of samples per batch

    Returns:
        List of batches. Each batch is (X_batch, y_batch) if y is provided,
        otherwise X_batch only.
    """
    X = np.asarray(X)
    if y is not None:
        y = np.asarray(y)

    n = X.shape[0]
    batches = []
    for start in range(0, n, batch_size):
        end = start + batch_size
        X_batch = X[start:end]
        if y is not None:
            batches.append((X_batch, y[start:end]))
        else:
            batches.append(X_batch)
    return batches