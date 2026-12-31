import torch
import torch.nn.functional as F

def cosine_similarity(v1: torch.Tensor, v2: torch.Tensor) -> float:
    """
    Calculate the cosine similarity of two vectors using PyTorch.
    Args:
        v1 (torch.Tensor): 1D tensor representing the first vector.
        v2 (torch.Tensor): 1D tensor representing the second vector.
    Returns:
        float: The cosine similarity of the two vectors.
    """
    # Implement your code here
    if not isinstance(v1, torch.Tensor) or not isinstance(v2, torch.Tensor):
        raise TypeError("Inputs must be torch.Tensors.")
    if v1.dim() != 1 or v2.dim() != 1:
        raise ValueError("Inputs must be 1D tensors.")
    if v1.shape != v2.shape:
        raise ValueError("Input vectors must have the same shape.")
    if v1.numel() == 0:
        raise ValueError("Input vectors cannot be empty.")

    # 用 float 计算，避免整数张量相除被截断
    v1_f = v1.to(torch.float64)
    v2_f = v2.to(torch.float64)

    # ---------- 零模长校验 ----------
    norm1 = torch.linalg.norm(v1_f)
    norm2 = torch.linalg.norm(v2_f)
    if norm1.item() == 0.0 or norm2.item() == 0.0:
        raise ValueError("Input vectors cannot have zero magnitude.")

    # ---------- 计算余弦相似度 ----------
    # 方式一：手写公式
    # sim = torch.dot(v1_f, v2_f) / (norm1 * norm2)

    # 方式二：直接用 PyTorch 内置函数（更省事）
    # 注意：F.cosine_similarity 对 1D 输入默认在 dim=0 上算，返回 0 维张量
    sim = F.cosine_similarity(v1_f, v2_f, dim=0)

    return float(sim.item())