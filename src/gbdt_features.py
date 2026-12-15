"""Feature transformations for the LightGBM model."""
import numpy as np
import pandas as pd
from scipy.special import ndtri, ndtr
from housing_core import row_features, TARGET, NUMERIC_RAW

GROUPS = ['State', 'StateMetro', 'StateCity', 'zip3', 'zip4']

def row_inputs(d):
    x = row_features(d, numeric_zip=True)
    x['zip4'] = d.Zip.str[:4]
    x['m'] = d.m.to_numpy()
    x['log_income'] = np.log(d.AnnualMedianHouseholdIncome.clip(lower=1))
    x['log_rent'] = np.log(d.RentIndex.clip(lower=1))
    x['rent_clipped'] = d.RentIndex.clip(upper=5000)
    return x

def zip_average(d):
    """One row per ZIP: mean numeric values/labels, latest official categories."""
    out = d.sort_values('m').drop_duplicates('Zip', keep='last').copy()
    cols = NUMERIC_RAW + ([TARGET] if TARGET in d else [])
    stats = d.groupby('Zip')[cols].mean()
    out[cols] = stats.reindex(out.Zip).to_numpy()
    return out.reset_index(drop=True)

def transform_target(y, scale):
    y = np.asarray(y, float)
    if scale == 'fraction':
        return y/100
    return ndtri(np.clip((y + .5) / 101, .005, .995)) if scale == 'probit' else y

def inverse_target(y, scale):
    if scale == 'fraction':
        return np.clip(100*y,0,100)
    return np.clip(101 * ndtr(y) - .5, 0, 100) if scale == 'probit' else np.clip(y, 0, 100)

def inner_ids(d, n=5, seed=710):
    keys = np.array(sorted(d.Zip.unique()))
    keys = np.random.RandomState(seed).permutation(keys)
    lookup = dict(zip(keys, np.arange(len(keys)) % n))
    return d.Zip.map(lookup).to_numpy()

class Hierarchy:
    """Smoothed hierarchy and group income slopes, fitted to independent ZIPs.

    Structural estimates regress transformed affordability on log income within
    groups. Slopes shrink to a pooled within-city slope; intercepts back off to
    the preceding hierarchy level evaluated at the query income.
    """
    def __init__(self, structural=False, alpha=10., scale='raw', cross=False):
        self.structural, self.alpha, self.scale = structural, alpha, scale
        self.groups = GROUPS + (['CityZip3','MetroZip3'] if cross else [])

    @staticmethod
    def inputs(d):
        x = row_inputs(d)
        x['CityZip3'] = x.StateCity+'|'+x.zip3
        x['MetroZip3'] = x.StateMetro+'|'+x.zip3
        return x

    def fit(self, d):
        d = zip_average(d)
        x = self.inputs(d)
        z = transform_target(d[TARGET], self.scale)
        income = x.log_income.to_numpy()
        ref = pd.DataFrame({'y': z, 'x': income, 'xx': income**2, 'xy': income*z})
        ref['city'] = x.StateCity.to_numpy()
        means = ref.groupby('city')[['y', 'x']].transform('mean')
        dx, dy = income-means.x, z-means.y
        self.slope = float(np.sum(dx*dy) / max(np.sum(dx*dx), 1e-8))
        self.slope = np.clip(self.slope, 0, 100 if self.scale == 'raw' else 5)
        self.mean, self.income = float(z.mean()), float(income.mean())
        self.stats = {}
        for c in self.groups:
            ref['group'] = x[c].to_numpy()
            self.stats[c] = ref.groupby('group').agg(
                n=('y', 'size'), y=('y', 'mean'), x=('x', 'mean'),
                xx=('xx', 'mean'), xy=('xy', 'mean'))
        return self

    def transform(self, d):
        x = self.inputs(d)
        income = x.log_income.to_numpy()
        out = pd.DataFrame(index=d.index)
        plain = np.full(len(d), self.mean)
        structural = self.mean + self.slope*(income-self.income)
        for c in self.groups:
            s = self.stats[c].reindex(x[c]).fillna(0)
            n, ym, xm = (s[k].to_numpy() for k in ['n','y','x'])
            w = n/(n+self.alpha)
            plain = w*ym+(1-w)*plain
            out[c+'_hier'] = inverse_target(plain, self.scale)
            out[c+'_support_zips'] = n
            if self.structural:
                variance = np.maximum(s.xx.to_numpy()-xm*xm, 0)
                covariance = s.xy.to_numpy()-xm*ym
                slope = (n*covariance+.5*self.slope)/(n*variance+.5)
                slope = np.clip(slope, 0, 100 if self.scale == 'raw' else 5)
                structural = w*(ym+slope*(income-xm))+(1-w)*structural
                out[c+'_price_pred'] = inverse_target(structural, self.scale)
                out[c+'_income_delta'] = np.where(n > 0, income-xm, 0)
                out[c+'_income_slope'] = slope
        return out

def encoded_inputs(fit, queries, mode, alpha=10.):
    """Every training-row target feature is fitted outside its inner ZIP fold."""
    scales = ['raw', 'probit'] if mode in ['struct','cross'] else ['raw']
    pieces, query_pieces = [], [[] for _ in queries]
    ids = inner_ids(fit)
    for scale in scales:
        values = None
        for k in range(5):
            bank = fit.iloc[np.flatnonzero(ids != k)]
            rows = np.flatnonzero(ids == k)
            assert not set(bank.Zip) & set(fit.iloc[rows].Zip)
            encoder = Hierarchy(mode in ['struct','cross'], alpha, scale, mode=='cross').fit(bank)
            block = encoder.transform(fit.iloc[rows])
            if values is None:
                values = np.empty((len(fit), block.shape[1]))
                columns = [scale+'_'+c for c in block]
            values[rows] = block.to_numpy()
        pieces.append(pd.DataFrame(values, columns=columns, index=fit.index))
        encoder = Hierarchy(mode in ['struct','cross'], alpha, scale, mode=='cross').fit(fit)
        for parts, query in zip(query_pieces, queries):
            block = encoder.transform(query)
            block.columns = columns
            parts.append(block)
    xf = pd.concat([row_inputs(fit)]+pieces, axis=1)
    xq = [pd.concat([row_inputs(q)]+parts, axis=1) for q,parts in zip(queries,query_pieces)]
    return xf, xq
