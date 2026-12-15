"""Target-encoded (TECF) features."""
import numpy as np
import pandas as pd
from housing_core import TARGET, NUMERIC_RAW, LeaveZipOutTargetEncoder, row_features

def features(fit, query, mode):
    """Fit label-derived transforms using outer-fit ZIPs only."""
    if mode == 'raw':
        columns = NUMERIC_RAW + ['State', 'City', 'Metro']
        x, q = fit[columns].copy(), query[columns].copy()
        for d, source in [(x, fit), (q, query)]:
            d['zip_numeric'] = source.Zip.astype(int)
            d['rent_to_income'] = 12 * source.RentIndex / source.AnnualMedianHouseholdIncome
            d['log_income'] = np.log(source.AnnualMedianHouseholdIncome.clip(lower=1))
            d['log_rent'] = np.log(source.RentIndex.clip(lower=1))
            for c in ['State', 'City', 'Metro']:
                d[c] = d[c].fillna('__MISSING__').astype(object)
        return x, q
    x, q = row_features(fit, numeric_zip=True), row_features(query, numeric_zip=True)
    cats = ['State', 'StateMetro', 'StateCity', 'zip2', 'zip3']
    enc = LeaveZipOutTargetEncoder(cats, alpha=20)
    if mode == 'tecf':
        zips = np.array(sorted(fit.Zip.unique()))
        shuffled = np.random.RandomState(2027).permutation(zips)
        inner_map = dict(zip(shuffled, np.arange(len(zips)) % 5))
        inner = fit.Zip.map(inner_map).to_numpy()
        tx = pd.DataFrame(index=x.index)
        for k in range(5):
            mask = inner == k
            encoder = LeaveZipOutTargetEncoder(cats, alpha=20)
            encoder.fit(x.iloc[~mask], fit[TARGET].to_numpy(float)[~mask], fit.Zip.iloc[~mask])
            values = encoder.transform(x.iloc[mask])
            for c in values:
                tx.loc[x.index[mask], c] = values[c].to_numpy()
        enc.fit(x, fit[TARGET].to_numpy(float), fit.Zip)
    else:
        tx = enc.fit_transform(x, fit[TARGET].to_numpy(float), fit.Zip)
    tq = enc.transform(q)
    numeric = list(x.select_dtypes(include='number').columns)
    return pd.concat([x[numeric], tx], axis=1), pd.concat([q[numeric], tq], axis=1)
