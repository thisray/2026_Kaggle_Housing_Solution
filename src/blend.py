"""Non-negative least squares blend with a free intercept."""
import numpy as np
from scipy.optimize import nnls

def fit_weights(p: np.ndarray, y: np.ndarray, intercept: bool) -> np.ndarray:
    a = np.c_[p, np.ones(len(p))] if intercept else p
    if intercept:
        # Intercept may be negative: solve NNLS on members after centering.
        mu_p, mu_y = p.mean(0), y.mean()
        w, _ = nnls(p - mu_p, y - mu_y)
        return np.r_[w, mu_y - mu_p @ w]
    w, _ = nnls(a, y)
    return w

def apply(p: np.ndarray, w: np.ndarray, intercept: bool) -> np.ndarray:
    return p @ w[:-1] + w[-1] if intercept else p @ w
