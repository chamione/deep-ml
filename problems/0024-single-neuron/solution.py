import numpy as np

def single_neuron_model(features, labels, weights, bias):
    X = np.asarray(features, dtype=float)   # shape: (n_samples, n_features)
    y = np.asarray(labels, dtype=float)     # shape: (n_samples,)
    w = np.asarray(weights, dtype=float)    # shape: (n_features,)

    # 线性组合 z = X·w + b
    z = X.dot(w) + bias

    # Sigmoid 激活
    probabilities = 1.0 / (1.0 + np.exp(-z))

    # 均方误差 MSE
    mse = np.mean((probabilities - y) ** 2)

    # 四舍五入到 4 位小数
    return np.round(probabilities, 4).tolist(), round(float(mse), 4)