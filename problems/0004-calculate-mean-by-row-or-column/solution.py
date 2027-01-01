def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    
    if not matrix:
        return []

    if mode=='row':
        return [sum(row)/len(row) for row in matrix]

    if mode=='column':
        num_rows=len(matrix)
        num_cols=len(matrix[0])

        return [
            sum(matrix[r][c] for r in range(num_rows)) / num_rows
            for c in range(num_cols)
        ]