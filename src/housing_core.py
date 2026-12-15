"""Column schema, row features, target encoder and submission checks."""
import numpy as np
import pandas as pd

TARGET = 'AffordabilityPercentageTrue'

KEYS = ['Zip', 'State']

NUMERIC_RAW = ['SampleSize', 'RentIndex', 'AnnualMedianHouseholdIncome',
               'OwnerPercent', 'RenterPercent', 'MedianHomeLengthofResidence',
               'AvgNumberofChildren', 'AvgNumberofAdults', 'AvgHouseholdSize',
               'AvgGenerationsinHousehold', 'YoungAdultinHouseholdPercent',
               'SeniorAdultinHouseholdPercent']

def normalize_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Preserve all rows and validate five-digit ZIP plus two-letter state."""
    missing = set(KEYS) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing actual CSV key columns: {sorted(missing)}')
    d = frame.copy()
    if d[KEYS].isna().any().any():
        raise ValueError('Null ZIP/State key')
    z = d.Zip.astype(str).str.strip()
    if not z.str.fullmatch(r'\d{1,5}').all():
        raise ValueError('ZIP must be 1–5 digits before zero padding; do not pass float IDs')
    d['Zip'] = z.str.zfill(5)
    d['State'] = d.State.astype(str).str.strip().str.upper()
    if not d.State.str.fullmatch(r'[A-Z]{2}').all():
        raise ValueError('State must be a two-letter code')
    return d

def _finite_vector(values, name: str) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a nonempty finite 1-D vector')
    return a

def row_features(frame: pd.DataFrame, numeric_zip: bool = False) -> pd.DataFrame:
    """Label-free row features with StateCity/StateMetro and optional numeric ZIP.

    Missing numbers remain NaN; no fitted statistics or external geography.
    """
    d = normalize_keys(frame)
    x = d[[c for c in NUMERIC_RAW + ['State', 'City', 'Metro'] if c in d]].copy()
    for c in ['State', 'City', 'Metro']:
        x[c] = x[c].fillna('__MISSING__').astype(str)
    x['StateCity'] = x.State + '|' + x.City
    x['StateMetro'] = x.State + '|' + x.Metro
    for k in [1, 2, 3]:
        x[f'zip{k}'] = d.Zip.str[:k]
    if numeric_zip:
        x['zip_numeric'] = d.Zip.astype(int)
    income = pd.to_numeric(d.AnnualMedianHouseholdIncome, errors='raise').replace(0, np.nan)
    rent = pd.to_numeric(d.RentIndex, errors='raise')
    adults = pd.to_numeric(d.AvgNumberofAdults, errors='raise').replace(0, np.nan)
    x['rent_missing'] = rent.isna().astype(int)
    x['rent_to_income'] = 12 * rent / income
    x['income_minus_40rent'] = income - 40 * rent
    ratio = (rent / income).where((rent / income) > 0)
    x['log_rent_to_income'] = np.log(ratio)
    x['children_per_adult'] = d.AvgNumberofChildren / adults
    x['household_composition_error'] = d.AvgHouseholdSize - d.AvgNumberofAdults - d.AvgNumberofChildren
    x['log_sample'] = np.log1p(d.SampleSize.where(d.SampleSize >= 0))
    x['owner_tenure'] = d.OwnerPercent * d.MedianHomeLengthofResidence
    nums = x.select_dtypes(include='number').columns
    x[nums] = x[nums].replace([np.inf, -np.inf], np.nan)
    return x

class LeaveZipOutTargetEncoder:
    """Smoothed category means excluding the entire training ZIP group.

    Fit on an outer training fold only. fit_transform returns training features
    with self-ZIP labels excluded; transform uses only those fitted references.
    Supports are row counts, not counts of independent ZIPs.
    """
    def __init__(self, columns: list[str], alpha: float = 20.0):
        if not columns or alpha <= 0:
            raise ValueError('Nonempty columns and strictly positive alpha required')
        self.columns, self.alpha = list(columns), float(alpha)

    @staticmethod
    def _cat(series: pd.Series) -> pd.Series:
        return series.astype('string').fillna('__MISSING__').astype(str)

    def fit(self, x: pd.DataFrame, y, groups) -> 'LeaveZipOutTargetEncoder':
        y = _finite_vector(y, 'target')
        groups = np.asarray(groups).astype(str)
        if len(y) != len(x) or len(groups) != len(x):
            raise ValueError('Length mismatch')
        if len(set(groups)) < 2:
            raise ValueError('Whole-group exclusion requires at least two groups')
        self.mean_ = float(y.mean())
        self.total_, self.count_ = float(y.sum()), len(y)
        ref = pd.DataFrame({'_g': groups, '_y': y})
        self.group_stats_ = ref.groupby('_g')._y.agg(['sum', 'count'])
        self.stats_, self.group_category_stats_ = {}, {}
        for c in self.columns:
            if c not in x:
                raise ValueError(f'Missing encoding column {c}')
            ref['_c'] = self._cat(x[c]).to_numpy()
            self.stats_[c] = ref.groupby('_c')._y.agg(['sum', 'count'])
            self.group_category_stats_[c] = ref.groupby(['_c', '_g'])._y.agg(['sum', 'count'])
        return self

    def fit_transform(self, x: pd.DataFrame, y, groups) -> pd.DataFrame:
        self.fit(x, y, groups)
        groups = np.asarray(groups).astype(str)
        gs = self.group_stats_.reindex(groups)
        prior = (self.total_ - gs['sum'].to_numpy()) / (self.count_ - gs['count'].to_numpy())
        out = pd.DataFrame(index=x.index)
        for c in self.columns:
            cats = self._cat(x[c])
            stats = self.stats_[c].reindex(cats.to_numpy())
            own_index = pd.MultiIndex.from_arrays([cats.to_numpy(), groups], names=['_c', '_g'])
            own = self.group_category_stats_[c].reindex(own_index).fillna(0)
            sums = stats['sum'].to_numpy() - own['sum'].to_numpy()
            counts = stats['count'].to_numpy() - own['count'].to_numpy()
            out[c + '_TE'] = (sums + self.alpha * prior) / (counts + self.alpha)
            out[c + '_support_rows'] = counts
        return out

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, 'stats_'):
            raise RuntimeError('Encoder must be fitted on a training fold first')
        out = pd.DataFrame(index=x.index)
        for c in self.columns:
            stats = self.stats_[c].reindex(self._cat(x[c]).to_numpy()).fillna(0)
            out[c + '_TE'] = (stats['sum'].to_numpy() + self.alpha * self.mean_) / (stats['count'].to_numpy() + self.alpha)
            out[c + '_support_rows'] = stats['count'].to_numpy()
        return out

def validate_submission(sample: pd.DataFrame, submission: pd.DataFrame) -> None:
    if list(sample.columns) != KEYS + [TARGET] or list(submission.columns) != list(sample.columns):
        raise ValueError('Submission headers must exactly match sample headers')
    if len(submission) != len(sample) or submission.duplicated(KEYS).any():
        raise ValueError('Wrong row count or duplicate keys')
    s, p = normalize_keys(sample), normalize_keys(submission)
    # Require original output spelling to preserve five-digit ZIP strings.
    if not submission.Zip.astype(str).str.fullmatch(r'\d{5}').all():
        raise ValueError('Submission ZIPs must retain all five digits')
    if list(zip(s.Zip, s.State)) != list(zip(p.Zip, p.State)):
        raise ValueError('Submission keys/order differ from sample')
    y = _finite_vector(submission[TARGET], 'submission prediction')
    if ((y < 0) | (y > 100)).any():
        raise ValueError('Submission predictions must be in [0,100]')

def make_submission(sample: pd.DataFrame, test: pd.DataFrame, predictions) -> pd.DataFrame:
    p = _finite_vector(predictions, 'test predictions')
    s, t = normalize_keys(sample), normalize_keys(test)
    if len(t) != len(p) or t.duplicated(KEYS).any():
        raise ValueError('Prediction length mismatch or duplicate test keys')
    t = t[KEYS].copy()
    t[TARGET] = np.clip(p, 0, 100)
    out = s[KEYS].merge(t, on=KEYS, how='left', sort=False, validate='one_to_one')
    if len(out) != len(t) or out[TARGET].isna().any():
        raise ValueError('Missing/excess keys in predictions')
    validate_submission(s, out)
    return out
