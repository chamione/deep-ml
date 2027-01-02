import math

def swish(x: float) -> float:
    if x >= 0:
        return x / (1 + math.exp(-x))
    else:
        ex = math.exp(x)
        return x * ex / (1 + ex)