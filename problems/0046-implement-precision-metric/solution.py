import torch

def precision(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    Calculates the precision metric for binary classification.

    Precision is defined as the ratio of true positives to the sum of
    true positives and false positives.

    Args:
        y_true: True binary labels (1D tensor)
        y_pred: Predicted binary labels (1D tensor)

    Returns:
        Precision value as a scalar tensor
    """
    y_true = y_true.bool()
    y_pred = y_pred.bool()

    # True Positives: actual positive AND predicted positive
    tp = (y_true & y_pred).sum().to(torch.float32)
    # False Positives: actual negative BUT predicted positive
    fp = (~y_true & y_pred).sum().to(torch.float32)

    denominator = tp + fp
    if denominator == 0:
        return torch.tensor(0.0, dtype=torch.float32, device=y_true.device)

    return tp / denominator