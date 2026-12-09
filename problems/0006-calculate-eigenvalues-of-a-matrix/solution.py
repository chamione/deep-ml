import math

def calculate_eigenvalues(matrix: list[list[float | int]]) -> list[float]:
    a, b = matrix[0]
    c, d = matrix[1]

    trace = a + d
    determinant = a * d - b * c

    discriminant = trace * trace - 4 * determinant
    sqrt_discriminant = math.sqrt(discriminant)

    eigenvalue1 = (trace + sqrt_discriminant) / 2
    eigenvalue2 = (trace - sqrt_discriminant) / 2

    return sorted([eigenvalue1, eigenvalue2], reverse=True)