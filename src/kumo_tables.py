"""Kumo Tabular input tables."""
import numpy as np
import pandas as pd
from housing_core import TARGET

def tables(sdm, x, y, q, device):
    fit_frame = x.reset_index(drop=True).copy()
    fit_frame[TARGET] = np.asarray(y, float)
    overrides = {name: 'numerical' if pd.api.types.is_numeric_dtype(fit_frame[name]) else 'categorical'
                 for name in fit_frame}
    overrides[TARGET] = 'numerical'
    fit_table = sdm.TableTensor.from_pandas(fit_frame, stypes=sdm.infer_stypes(fit_frame, overrides=overrides), device=device)
    query_frame = q.reset_index(drop=True).copy()
    query_types = {name: overrides[name] for name in query_frame}
    query_table = sdm.TableTensor.from_pandas(query_frame,
        stypes=sdm.infer_stypes(query_frame, overrides=query_types), device=device)
    return fit_table.drop_columns(TARGET), fit_table[:, TARGET], query_table
