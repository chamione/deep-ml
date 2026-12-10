import numpy as np

def solve_jacobi(A: np.ndarray, b: np.ndarray, n: int) -> list:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    size = A.shape[0]
    x = np.zeros(size, dtype=float)

    # 拆分 A = D + R，其中 D 为对角部分，R 为剩余部分
    diag = np.diag(A).copy()
    D_inv = np.diag(1.0 / diag)
    R = A - np.diag(diag)

    for _ in range(n):
        # x_new = D^{-1} (b - R x)
        x = D_inv @ (b - R @ x)

    # 全精度迭代，仅在最后四舍五入到 4 位小数
    return [round(float(v), 4) for v in x]