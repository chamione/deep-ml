import numpy as np

def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    arr = np.array(matrix, dtype=float)
    if mode == 'column':
        result = np.mean(arr, axis=0)
    elif mode == 'row':
        result = np.mean(arr, axis=1)
    
    return result.tolist()