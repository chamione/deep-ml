def transform_basis(B: list[list[float]], C: list[list[float]]) -> list[list[float]]:
    n = len(C)
    m = len(B[0])  # number of columns of B (== n for square bases, kept general)

    # Build augmented matrix [C | I]
    aug = [
        [float(C[i][j]) for j in range(n)]
        + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]

    # Gauss–Jordan elimination with partial pivoting
    for col in range(n):
        # 1) pick pivot row with largest |value| in this column (numerical stability)
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        # 2) normalize the pivot row so pivot becomes 1
        pivot = aug[col][col]
        aug[col] = [v / pivot for v in aug[col]]

        # 3) eliminate this column from all other rows
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                aug[r] = [aug[r][k] - factor * aug[col][k] for k in range(2 * n)]

    # Right half of the augmented matrix is C⁻¹
    inv = [row[n:] for row in aug]

    # P = C⁻¹ · B  (plain Python list[list[float]])
    return [
        [sum(inv[i][k] * B[k][j] for k in range(n)) for j in range(m)]
        for i in range(n)
    ]