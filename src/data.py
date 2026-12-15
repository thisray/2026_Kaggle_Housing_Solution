"""Data loading, July features with June labels, and whole-ZIP folds."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from housing_core import TARGET, normalize_keys

N_FOLDS = 5

FOLD_SEED = 2026

FOLD_HASH = '3ab84a640e688eec'

def load_frames(data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return normalized train/test/sample with a numeric `m` month column."""
    d = Path(data_dir)
    read = lambda n: normalize_keys(pd.read_csv(d / n, dtype={'Zip': str, 'State': str}))
    train, test, sample = read('train.csv'), read('test.csv'), read('sample_submission.csv')
    for frame in (train, test):
        frame['m'] = pd.to_datetime(frame.Month).dt.month.astype(int)
    seen = set(train.Zip)
    test['seen'] = test.Zip.isin(seen)
    return train, test, sample

def zip_folds(train: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> dict[str, int]:
    zips = np.array(sorted(train.Zip.unique()))
    perm = np.random.RandomState(seed).permutation(len(zips))
    return dict(zip(zips[perm], np.arange(len(zips)) % n_folds))

def fold_hash(fold_of: dict[str, int]) -> str:
    text = ','.join(f'{z}:{fold_of[z]}' for z in sorted(fold_of))
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def attach_folds(train: pd.DataFrame) -> pd.DataFrame:
    fold_of = zip_folds(train)
    h = fold_hash(fold_of)
    if h != FOLD_HASH:
        raise RuntimeError(f'Fold hash {h} != {FOLD_HASH}; data or key normalization changed')
    out = train.copy()
    out['fold'] = out.Zip.map(fold_of).astype(int)
    return out

def july_frame(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Align July Seen features with June proxy labels and whole-ZIP folds.

    `train` must carry `fold` from attach_folds; June labels are not July ground truth.
    """
    jun = train[train.m == 6].set_index('Zip')
    jul = test[test.seen].set_index('Zip')
    if set(jul.index) != set(jun.index):
        raise ValueError('July Seen rows do not cover the training ZIPs')
    jul = jul.loc[jun.index].copy()
    jul[TARGET] = jun[TARGET]
    jul['fold'] = jun['fold']
    jul['m'] = 7
    return jul.drop(columns=['seen']).reset_index()

def july_split(train: pd.DataFrame, july: pd.DataFrame, fold: int, mode: str = 'july') -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit/held frames for one outer fold of the July protocol; held = July rows of the held-out ZIPs.

    mode 'july': fit on July rows of the other folds; 'june_july': June + July rows; 'all': May + June + July rows.
    """
    held = july[july.fold == fold]
    parts = [july[july.fold != fold]]
    if mode in ('june_july', 'all'):
        months = [6] if mode == 'june_july' else [5, 6]
        parts.append(train[(train.fold != fold) & train.m.isin(months)].drop(columns=['seen'], errors='ignore'))
    elif mode != 'july':
        raise ValueError(f'Unknown July mode {mode}')
    fit = pd.concat(parts, ignore_index=True)
    if set(fit.Zip) & set(held.Zip):
        raise AssertionError('Held-out ZIP leaked into July fit rows')
    return fit, held
