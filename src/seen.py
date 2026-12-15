"""Probit calibration of Seen ZIPs."""
import numpy as np
from scipy.special import ndtri, ndtr
from scipy.optimize import brentq

def probit(y, a):
    # Infinite latent endpoints preserve exactly observed 0 and 100 without pseudocounts.
    return 100 * ndtr(ndtri(np.asarray(y) / 100) - a)

def match_probit(y, target):
    return float(brentq(lambda a: probit(y, a).mean() - target, -10, 10, xtol=1e-14))
