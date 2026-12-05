import numpy as np

def transform_matrix(A, T, S):
    A = np.array(A, dtype=float)
    T = np.array(T, dtype=float)
    S = np.array(S, dtype=float)
    
    # Check dimensions
    if A.ndim != 2:
        return -1
    m, n = A.shape
    
    if T.shape != (m, m):
        return -1
    if S.shape != (n, n):
        return -1
    
    # Check invertibility
    if np.linalg.det(T) == 0:
        return -1
    if np.linalg.det(S) == 0:
        return -1
    
    try:
        T_inv = np.linalg.inv(T)
    except np.linalg.LinAlgError:
        return -1
    
    result = T_inv @ A @ S
    return result.tolist()