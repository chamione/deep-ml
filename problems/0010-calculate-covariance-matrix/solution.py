import torch

def calculate_covariance_matrix(vectors) -> torch.Tensor:
    """
    Calculate the covariance matrix for given feature vectors using PyTorch.
    Input: 2D array-like of shape (n_features, n_observations).
    Returns a tensor of shape (n_features, n_features).
    """
    v_t = torch.tensor(vectors, dtype=torch.float)
    v_centered=v_t-v_t.mean(dim=1,keepdim=True)
    N=v_t.shape[1]
    cov=v_centered@v_centered.T/(N-1)

    return cov
