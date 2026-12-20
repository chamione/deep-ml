import numpy as np

def accuracy_score(y_true, y_pred):
    # Compare element-wise and take the mean of matches
    return np.mean(y_true == y_pred)