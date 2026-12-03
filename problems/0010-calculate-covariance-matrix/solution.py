import numpy as np

def calculate_covariance_matrix(vectors: list[list[float]]) -> list[list[float]]:
    X=np.array(vectors, dtype=float)
    X_centered=X-X.mean(axis=1, keepdims=True)
    N=X.shape[1]
    cov=X_centered @X_centered.T/(N-1)
    
    return cov.tolist()