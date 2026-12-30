def orthogonal_projection(v, L):
    """
    Compute the orthogonal projection of vector v onto line L.

    :param v: The vector to be projected
    :param L: The line vector defining the direction of projection
    :return: List representing the projection of v onto L
    """
    if len(v) != len(L):
        raise ValueError("Vectors v and L must have the same length")

    denom = sum(li * li for li in L)
    if denom == 0:
        raise ValueError("Line vector L must be non-zero")

    dot_product = sum(vi * li for vi, li in zip(v, L))
    scale = dot_product / denom

    result = []
    for li in L:
        value = round(scale * li, 3)
        if value == 0.0:  # Avoid returning -0.0
            value = 0.0
        result.append(value)

    return result


# Example
v = [3, 4]
L = [1, 0]
print(orthogonal_projection(v, L))  # [3.0, 0.0]