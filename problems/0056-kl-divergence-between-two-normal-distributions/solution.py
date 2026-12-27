import torch

def kl_divergence_normal(mu_p, sigma_p, mu_q, sigma_q) -> torch.Tensor:
    mu_p = torch.as_tensor(mu_p, dtype=torch.float64)
    sigma_p = torch.as_tensor(sigma_p, dtype=torch.float64)
    mu_q = torch.as_tensor(mu_q, dtype=torch.float64)
    sigma_q = torch.as_tensor(sigma_q, dtype=torch.float64)

    if torch.any(sigma_p <= 0) or torch.any(sigma_q <= 0):
        raise ValueError("sigma_p and sigma_q must be positive")

    kl = 0.5 * (
        2.0 * (torch.log(sigma_q) - torch.log(sigma_p))
        + (sigma_p.pow(2) + (mu_p - mu_q).pow(2)) / sigma_q.pow(2)
        - 1.0
    )
    return kl