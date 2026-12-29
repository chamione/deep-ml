import torch

def compressed_row_sparse_matrix(dense_matrix) -> tuple:
    """
    Convert a dense matrix to its Compressed Row Sparse (CSR) representation
    using PyTorch's built-in sparse CSR tensor support.

    :param dense_matrix: 2D list representing a dense matrix
    :return: A tuple containing (values tensor, column indices tensor, row pointer tensor)
    """
    # 1. 转为稠密张量
    dense = torch.tensor(dense_matrix, dtype=torch.float64)

    # 2. 转为 CSR 稀疏张量
    csr = dense.to_sparse_csr()

    # 3. 取出三个分量
    values = csr.values()                # 非零元素，按行优先排列
    column_indices = csr.col_indices()   # 每个非零元素的列号
    row_pointers = csr.crow_indices()    # 每行起始位置（长度 n_rows + 1）

    return values, column_indices, row_pointers