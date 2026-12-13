import math

def softmax(scores: list[float]) -> list[float]:
    if not scores:
        return []

    max_score = max(scores)
    exps = [math.exp(score - max_score) for score in scores]
    total = sum(exps)

    return [value / total for value in exps]