import torch

def phi_corr(x: list[int], y: list[int]) -> float:
    """
    Calculate the Phi coefficient between two binary variables using PyTorch.

    Args:
        x (list[int]): A list of binary values (0 or 1).
        y (list[int]): A list of binary values (0 or 1).

    Returns:
        float: The Phi coefficient rounded to 4 decimal places.
    """
    xt = torch.tensor(x, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)

    n11 = torch.sum(xt * yt)
    n10 = torch.sum(xt * (1 - yt))
    n01 = torch.sum((1 - xt) * yt)
    n00 = torch.sum((1 - xt) * (1 - yt))

    numerator = n11 * n00 - n10 * n01
    denominator = torch.sqrt(
        (n10 + n11) *
        (n00 + n01) *
        (n01 + n11) *
        (n00 + n10)
    )

    if denominator.item() == 0:
        return 0.0

    val = (numerator / denominator).item()
    return round(val, 4)