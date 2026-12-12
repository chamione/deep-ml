import torch

def single_neuron_model(features, labels, weights, bias):
    # 转成张量
    X = torch.tensor(features, dtype=torch.float32)   # (n_samples, n_features)
    y = torch.tensor(labels, dtype=torch.float32)     # (n_samples,)
    w = torch.tensor(weights, dtype=torch.float32)    # (n_features,)
    b = torch.tensor(bias, dtype=torch.float32)

    # 线性组合 z = X·w + b
    z = X @ w + b

    # Sigmoid 激活
    probabilities = torch.sigmoid(z)

    # 均方误差 MSE
    mse = torch.mean((probabilities - y) ** 2)

    # 四舍五入到 4 位小数
    probs_rounded = torch.round(probabilities * 10000) / 10000
    mse_rounded = torch.round(mse * 10000) / 10000

    return probs_rounded.tolist(), mse_rounded.item()