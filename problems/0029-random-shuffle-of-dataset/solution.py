import numpy as np

def shuffle_data(X, y, seed=None):
    """
    Shuffle the rows of X and entries of y with the same random permutation,
    so that X[i] and y[i] stay paired.

    Parameters
    ----------
    X : np.ndarray
        Feature array of shape (n, ...).
    y : np.ndarray
        Label array of shape (n, ...).
    seed : int or None, optional
        If given, np.random.seed(seed) is called first for reproducibility.

    Returns
    -------
    tuple of np.ndarray
        (X_shuffled, y_shuffled)
    """
    if seed is not None:
        np.random.seed(seed)

    n = X.shape[0]
    idx = np.random.permutation(n)
    return X[idx], y[idx]