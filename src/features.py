"""Label-free context and ratio features."""
import numpy as np
import pandas as pd
from raw_features import features as raw_features
from context import GROUPS, VARS, loo_mean
from ratios import add_ratios


def context_table(pool):
    allj = pool.copy()
    allj['StateCity'] = allj.State + '|' + allj.City.fillna('_')
    allj['StateMetro'] = allj.State + '|' + allj.Metro.fillna('_')
    allj['zip3'] = allj.Zip.str[:3]
    allj['log_inc'] = np.log(allj.AnnualMedianHouseholdIncome)
    allj['log_rent'] = np.log(allj.RentIndex)
    allj['app'] = allj.AvgNumberofAdults / allj.AvgHouseholdSize
    allj = allj.set_index('Zip')
    ctx = pd.DataFrame(index=allj.index)
    for group in GROUPS:
        ctx[f'n_{group}'] = allj.groupby(group)['log_inc'].transform('size')
        for column in VARS:
            mean, _ = loo_mean(allj, group, column)
            ctx[f'{column}_rel_{group}'] = allj[column] - mean
    return ctx


def feature_pair(pool, fit, query, numeric_zip=False):
    x, q = raw_features(fit, query, 'raw')
    x, q = add_ratios(x, fit), add_ratios(q, query)
    ctx = context_table(pool)
    if numeric_zip:
        x['Zip'] = fit.Zip.to_numpy().astype(int)
        q['Zip'] = query.Zip.to_numpy().astype(int)
    x = pd.concat([x.reset_index(drop=True), ctx.reindex(fit.Zip).reset_index(drop=True)], axis=1)
    q = pd.concat([q.reset_index(drop=True), ctx.reindex(query.Zip).reset_index(drop=True)], axis=1)
    assert list(x) == list(q) and len(x.columns) == 52
    return x.replace([np.inf, -np.inf], np.nan), q.replace([np.inf, -np.inf], np.nan)
