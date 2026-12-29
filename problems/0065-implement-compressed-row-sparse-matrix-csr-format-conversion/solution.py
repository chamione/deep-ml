def compressed_row_sparse_matrix(dense_matrix):
    """
    Convert a dense matrix to its Compressed Row Sparse (CSR) representation.

    :param dense_matrix: 2D list representing a dense matrix
    :return: A tuple containing (values array, column indices array, row pointer array)
    """
    values = []
    column_indices = []
    row_pointers = [0]  # 每行起始位置，第一个指针固定为 0

    for row in dense_matrix:
        for col, value in enumerate(row):
            if value != 0:
                values.append(value)
                column_indices.append(col)
        # 记录该行处理完后，values 数组中累计元素个数
        row_pointers.append(len(values))

    return values, column_indices, row_pointers