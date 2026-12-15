"""Leave-self-out group means for the context features."""
import numpy as np
import pandas as pd

GROUPS = ['StateCity', 'StateMetro', 'zip3', 'State']

VARS = ['log_inc', 'log_rent', 'OwnerPercent', 'app', 'MedianHomeLengthofResidence', 'SeniorAdultinHouseholdPercent']

def loo_mean(frame, group, col):
    g = frame.groupby(group)[col]
    s, n = g.transform('sum'), g.transform('count')
    own = frame[col].notna().astype(float)
    return (s - frame[col].fillna(0)) / (n - own).replace(0, np.nan), n - own
