"""fastText + random TARTE embeddings and the Ridge residual head."""
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.linear_model import RidgeCV
from housing_core import NUMERIC_RAW

ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
SCHEMA = {
    'Zip': 'Zip Code', 'Month': 'Month', 'State': 'State', 'City': 'City', 'Metro': 'Metro',
    'SampleSize': 'Sample Size', 'RentIndex': 'Rent Index',
    'AnnualMedianHouseholdIncome': 'Annual Median Household Income',
    'OwnerPercent': 'Owner Percent', 'RenterPercent': 'Renter Percent',
    'MedianHomeLengthofResidence': 'Median Home Length of Residence',
    'AvgNumberofChildren': 'Average Number of Children', 'AvgNumberofAdults': 'Average Number of Adults',
    'AvgHouseholdSize': 'Average Household Size', 'AvgGenerationsinHousehold': 'Average Generations in Household',
    'YoungAdultinHouseholdPercent': 'Young Adult in Household Percent',
    'SeniorAdultinHouseholdPercent': 'Senior Adult in Household Percent',
}


def representations(july, new, fasttext_path, architecture):
    import torch
    import fasttext
    from tarte_model import TARTE_Pretrain_NN
    names = ['Zip', 'Month', 'State', 'City', 'Metro'] + NUMERIC_RAW
    categories = names[:5]
    frame = pd.concat([july[names], new[names]], ignore_index=True)
    for col in categories:
        frame[col] = frame[col].astype(object)
    frame['Month'] = 'July'
    unique = set(SCHEMA.values()) | {'__masked__'}
    for col in categories:
        unique.update(frame[col].dropna().astype(str).str.lower())
    fast = fasttext.load_model(str(fasttext_path))
    vectors = {s: fast.get_sentence_vector(s).astype(np.float32) for s in sorted(unique)}
    del fast
    gc.collect()
    fit_mask = np.arange(len(frame)) < len(july)
    power = PowerTransformer()
    scaled = power.fit(frame.loc[fit_mask, NUMERIC_RAW]).transform(frame[NUMERIC_RAW])
    assert not np.isinf(scaled).any()
    x = np.full((len(frame), len(names)+1, 300), -1, dtype=np.float32)
    e = x.copy()
    mask = np.ones((len(frame), len(names)+1), dtype=bool)
    x[:, 0] = 1
    e[:, 0] = 1
    mask[:, 0] = False
    for row in range(len(frame)):
        token = 1
        for col in categories:
            value = frame.iloc[row][col]
            if pd.isna(value):
                continue
            x[row, token] = vectors[str(value).lower()]
            e[row, token] = vectors[SCHEMA[col]]
            mask[row, token] = False
            token += 1
        for number, col in enumerate(NUMERIC_RAW):
            if np.isnan(scaled[row, number]):
                continue
            x[row, token] = scaled[row, number]*vectors[SCHEMA[col]]
            e[row, token] = vectors[SCHEMA[col]]
            mask[row, token] = False
            token += 1
    torch.manual_seed(2026)
    kwargs = {k: architecture[k] for k in ('dim_input', 'dim_transformer', 'dim_feedforward',
                                         'num_heads', 'num_layers_transformer', 'dropout')}
    kwargs['dim_projection'] = 768
    model = TARTE_Pretrain_NN(**kwargs)
    model.tarte_linear = torch.nn.ModuleDict({'tab_enc': torch.nn.Identity()})
    model.layer_norm = torch.nn.LayerNorm(768)
    model.eval()
    tensors = tuple(torch.from_numpy(v) for v in (x, e, mask))
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(frame), 32):
            ids = np.ascontiguousarray(np.arange(start, min(start+32, len(frame))))
            chunks.append(model(*(v[ids] for v in tensors))[0].numpy())
    embeddings = np.concatenate(chunks)
    assert embeddings.shape == (len(frame), 768) and np.isfinite(embeddings).all()
    return embeddings, fit_mask, power


def train_infer(july, new, labels, fasttext_path, architecture, output):
    import joblib
    embeddings, fit_mask, power = representations(july, new, fasttext_path, architecture)
    scale = StandardScaler().fit(embeddings[fit_mask])
    fit_x, query_x = scale.transform(embeddings[fit_mask]), scale.transform(embeddings[~fit_mask])
    head = RidgeCV(alphas=ALPHAS, cv=None).fit(fit_x, labels)
    correction = head.predict(query_x)
    np.savez(output / 'frozen_prediction.npz', correction=correction,
             new_keys=new[['Zip', 'State']].to_numpy(str))
    state = {'power': power, 'scale': scale, 'head': head}
    joblib.dump(state, output / 'tarte_head.joblib')
    (output / 'head.json').write_text(json.dumps({
        'coef': head.coef_.tolist(), 'coef_dtype': str(head.coef_.dtype),
        'intercept': float(head.intercept_), 'alpha': float(head.alpha_),
        'mean': scale.mean_.tolist(), 'scale': scale.scale_.tolist(),
        'power_lambdas': power.lambdas_.tolist()}, indent=2)+'\n')
    return correction
