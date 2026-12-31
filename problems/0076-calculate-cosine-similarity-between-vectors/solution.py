import numpy as np

def cosine_similarity(v1, v2):
    """
    Calculate the cosine_similarity of two vectors.
    Args:
        vec1 (numpy.ndarray): 1D array representing the first vector.
        vec2 (numpy.ndarray): 1D array representing the second vector.
    Returns:
        The cosine_similarity of the two vectors.
    """
    # Implement your code here
    # 校验输入
    if not isinstance(v1, np.ndarray) or not isinstance(v2, np.ndarray):
        raise TypeError("Inputs must be numpy arrays.")
    if v1.shape != v2.shape:
        raise ValueError("Input vectors must have the same shape.")
    if v1.size == 0:
        raise ValueError("Input vectors cannot be empty.")

    # 计算模长
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    # 防止零向量（零模长会导致除以 0）
    if norm1 == 0 or norm2 == 0:
        raise ValueError("Input vectors cannot have zero magnitude.")

    # 点积 / (模长乘积)
    return float(np.dot(v1, v2) / (norm1 * norm2))