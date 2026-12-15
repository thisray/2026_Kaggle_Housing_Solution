"""TabPFN 3.5 and Kumo Tabular fit and predict."""
import gc
from pathlib import Path
import numpy as np
import pandas as pd
from housing_core import TARGET


def tabpfn_predict(x, y, q, checkpoint, estimators, seed, device):
    import torch
    from tabpfn import TabPFNRegressor
    categorical = [i for i, column in enumerate(x) if not pd.api.types.is_numeric_dtype(x[column])]
    model = TabPFNRegressor(
        n_estimators=estimators, model_path=str(checkpoint),
        categorical_features_indices=categorical or None, device=device,
        inference_precision=torch.float32, random_state=seed, n_preprocessing_jobs=1,
        ignore_pretraining_limits=True, fit_mode='fit_with_cache',
        keep_cache_on_device=False, memory_saving_mode=True, kv_cache_precision='auto')
    model.fit(x, y)
    pred = np.clip(np.concatenate([np.asarray(model.predict(q.iloc[i:i+256])).reshape(-1)
                                  for i in range(0, len(q), 256)]), 0, 100)
    assert len(pred) == len(q) and np.isfinite(pred).all()
    del model
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return pred


def kumo_predict(pool, fit, query, checkpoint, device):
    import torch
    import sdm
    import sdm.models.kumo.tabular.model as native_model
    from features import feature_pair
    from kumo_tables import tables
    x, q = feature_pair(pool, fit, query, numeric_zip=True)

    def frozen_checkpoint(**kwargs):
        assert kwargs['repo_id'] == 'nvidia/Kumo-Tabular'
        assert kwargs['filename'] == 'large/regressor.pt' and kwargs['revision'] == 'v1.0.1'
        return Path(checkpoint)

    original_download = native_model.download_checkpoint
    native_model.download_checkpoint = frozen_checkpoint
    try:
        with torch.inference_mode(), torch.amp.autocast(device, enabled=False):
            xt, yt, qt = tables(sdm, x, fit[TARGET].to_numpy(float), q, device)
            model = sdm.models.KumoTabular(task='regression', size='large', device=device)
            model.to(dtype=torch.float32).eval()
            generator = torch.Generator(device).manual_seed(2026)
            model.fit(x=xt, y=yt, num_estimators=16, estimator_batch_size=1, generator=generator)
            chunks = []
            for first in range(0, len(query), 256):
                values = model.predict(qt[first:first+256]).numerical.detach().float().cpu().numpy()
                assert values.shape == (min(256, len(query)-first), 999) and np.isfinite(values).all()
                assert np.all(np.diff(values, axis=1) >= -1e-4)
                chunks.append(values)
            quantiles = np.concatenate(chunks)
            # Mean the original-scale quantiles first, then clip the point.
            pred = np.clip(quantiles.mean(axis=1).astype(float), 0, 100)
            model.clear()
    finally:
        native_model.download_checkpoint = original_download
    return pred
