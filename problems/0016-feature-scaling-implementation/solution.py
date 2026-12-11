import torch

def feature_scaling(data) -> tuple[torch.Tensor, torch.Tensor]:
    """
    使用 PyTorch 对输入数据进行标准化和最小-最大归一化。

    参数:
        data: 二维 NumPy 数组、列表或 Tensor，形状为 (m, n)

    返回:
        (standardized_data, normalized_data)
        两个结果均四舍五入到小数点后 4 位。
    """
    data_t = torch.as_tensor(data, dtype=torch.float32)

    # 标准化: (x - mean) / std，其中 std 为总体标准差 ddof=0
    mean = data_t.mean(dim=0, keepdim=True)
    std = data_t.std(dim=0, unbiased=False, keepdim=True)

    # 防止常数列除以 0，常数列标准化结果设为 0
    std_safe = torch.where(std == 0, torch.ones_like(std), std)
    standardized = (data_t - mean) / std_safe
    standardized = torch.where(std == 0, torch.zeros_like(standardized), standardized)

    # 最小-最大归一化: (x - min) / (max - min)
    min_vals = data_t.min(dim=0, keepdim=True).values
    max_vals = data_t.max(dim=0, keepdim=True).values
    ranges = max_vals - min_vals

    # 防止常数列除以 0，常数列归一化结果设为 0
    ranges_safe = torch.where(ranges == 0, torch.ones_like(ranges), ranges)
    normalized = (data_t - min_vals) / ranges_safe
    normalized = torch.where(ranges == 0, torch.zeros_like(normalized), normalized)

    # 四舍五入到小数点后 4 位
    standardized = torch.round(standardized * 10000) / 10000
    normalized = torch.round(normalized * 10000) / 10000

    return standardized, normalized