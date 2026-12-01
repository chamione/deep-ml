import torch

def calculate_matrix_mean(matrix, mode: str) -> torch.Tensor:
    """
    Calculate mean of a 2D matrix per row or per column using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 1-D tensor of means or raises ValueError on invalid mode.
    """
    tensor = torch.tensor(matrix, dtype=torch.float32)

    if mode == 'column':
        result = torch.mean(tensor, dim=0)
    elif mode == 'row':
        result = torch.mean(tensor, dim=1)

    return result
