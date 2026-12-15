"""Raw and TECF features."""
from housing_core import NUMERIC_RAW
from encoded_features import features as encoded_features

def features(fit, query, mode):
    if mode != 'raw':
        return encoded_features(fit, query, mode)
    columns = ['Zip', 'State', 'City', 'Metro', 'Month'] + NUMERIC_RAW
    x, q = fit[columns].copy(), query[columns].copy()
    for frame in (x, q):
        for column in columns[:5]:
            frame[column] = frame[column].fillna('__MISSING__').astype(object)
    return x, q
