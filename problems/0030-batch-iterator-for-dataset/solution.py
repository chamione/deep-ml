import torch
from torch.utils.data import TensorDataset, DataLoader


def batch_iterator(X, y=None, batch_size=64):
    """
    Batch iterator for a dataset represented as PyTorch tensors.

    Args:
        X: Tensor of shape (n_samples, n_features)
        y: Optional Tensor of shape (n_samples,)
        batch_size: Number of samples per batch

    Returns:
        List of Tensor batches (or (X_batch, y_batch) pairs if y is provided)
    """
    if y is not None:
        # TensorDataset yields (X[i], y[i]) pairs; DataLoader collates them
        # into (X_batch, y_batch) tuples, preserving sample order (shuffle=False).
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        return list(loader)
    else:
        # TensorDataset(X) yields (X[i],) 1-tuples; DataLoader collates them
        # into (X_batch,) 1-tuples, so we unwrap to get X_batch only.
        dataset = TensorDataset(X)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        return [batch[0] for batch in loader]