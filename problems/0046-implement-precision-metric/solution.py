import numpy as np
def precision(y_true, y_pred):
    # Your code here
    y_ture = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # True Positives: actual positive AND predicted positive
    tp = np.sum((y_true == 1) & (y_pred == 1))
    # False Positives: actual negative BUT predicted positive
    fp = np.sum((y_true == 0) & (y_pred == 1))

    denominator = tp + fp
    if denominator == 0:
        return 0.0

    return tp / denominator