"""Solution pipeline. Run one stage per call, in the order given in README.md."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['gbdt', 'pfn', 'compose', 'kumo', 'c16', 'tarte', 'c17'])
    parser.add_argument('--data', type=Path, default=PACKAGE/'data/raw')
    parser.add_argument('--assets', type=Path, default=PACKAGE/'assets')
    parser.add_argument('--work', type=Path, default=PACKAGE/'runtime')
    parser.add_argument('--member', choices=['raw2026', 'raw2027', 'raw2028', 'tecf2026', 'ctx2026', 'ctx2027', 'ctx2028'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    recipe = read_json(PACKAGE/'config/recipe.json')
    from csv_packaging import sha256
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    for variable in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[variable] = str(1 if args.stage == 'gbdt' else 4)
    os.environ['OMP_NUM_THREADS'] = str(6 if args.stage == 'gbdt' else 4)
    for variable in ('HF_HUB_OFFLINE', 'HF_HUB_DISABLE_IMPLICIT_TOKEN', 'HF_HUB_DISABLE_TELEMETRY', 'TABPFN_DISABLE_TELEMETRY'):
        os.environ[variable] = '1'
    if args.stage == 'tarte':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import pandas as pd
    from data import load_frames, attach_folds, july_frame, july_split
    from housing_core import TARGET, KEYS, make_submission, validate_submission
    from csv_packaging import write_new_rows, add_correction
    from blend import fit_weights, apply
    for filename, expected in recipe['data_sha256'].items():
        assert sha256(args.data/filename) == expected, (filename, 'Official data differs')
    history, pool, sample = load_frames(args.data)
    history = attach_folds(history)
    july = july_frame(history, pool)
    assert len(july) == 6830 and len(pool) == len(sample) == 8534
    assert pool[KEYS].equals(sample[KEYS])
    new = pool[~pool.seen].drop(columns='seen').reset_index(drop=True)
    assert len(new) == 1704 and not set(new.Zip)&set(july.Zip)
    y = july[TARGET].to_numpy(float)
    keys = pd.MultiIndex.from_frame(july[KEYS])
    test_keys = pd.MultiIndex.from_frame(pool[KEYS])
    oof_dir = args.work/'oof'
    oof_dir.mkdir(exist_ok=True)

    def save_member(name, oof, test_pred):
        frame = july[KEYS+['fold', TARGET]].copy()
        frame['pred'] = oof
        frame.to_csv(oof_dir/f'{name}.csv', index=False)
        frame = pool[KEYS+['seen']].copy()
        frame['pred'] = test_pred
        frame.to_csv(oof_dir/f'{name}__test.csv', index=False)

    def member(name):
        frame = pd.read_csv(oof_dir/f'{name}.csv', dtype={'Zip': str, 'State': str}).set_index(KEYS).loc[keys]
        np.testing.assert_array_equal(frame.fold, july.fold)
        np.testing.assert_array_equal(frame[TARGET], y)
        test = pd.read_csv(oof_dir/f'{name}__test.csv', dtype={'Zip': str, 'State': str}).set_index(KEYS).loc[test_keys]
        return frame.pred.to_numpy(float), test.pred.to_numpy(float)

    if args.stage in ('gbdt', 'pfn'):
        name = 'gbdt' if args.stage == 'gbdt' else args.member
        if name is None:
            parser.error('pfn requires --member')
        if (oof_dir/f'{name}.csv').exists() or (oof_dir/f'{name}__test.csv').exists():
            raise FileExistsError(f'Use a fresh work directory for {name}')
        if args.stage == 'gbdt':
            from gbdt import mixed_predict
            predict = lambda fit, query: mixed_predict(fit, [query], 5., encoding='cross')[0]
        else:
            import torch
            from models import tabpfn_predict
            from raw_features import features as base_features
            from features import feature_pair
            torch.set_num_threads(4)
            torch.set_num_interop_threads(1)
            checkpoint = args.assets/'tabpfn/tabpfn-v3.5-20260909.safetensors'
            assert sha256(checkpoint) == recipe['tabpfn']['checkpoint_sha256']
            setting = recipe['tabpfn']['members'][name]

            def predict(fit, query):
                if setting['features'] == 'ctx_ratios':
                    x, q = feature_pair(pool, fit, query)
                else:
                    x, q = base_features(fit, query, setting['features'])
                return tabpfn_predict(x, fit[TARGET].to_numpy(float), q, checkpoint,
                                      setting['estimators'], setting['seed'], args.device)
        oof = np.full(len(july), np.nan)
        for fold in range(5):
            fit, held = july_split(history, july, fold, 'july')
            oof[held.index] = predict(fit, held)
        test_pred = predict(july, pool)
        assert np.isfinite(oof).all() and np.isfinite(test_pred).all()
        save_member(name, oof, test_pred)
    elif args.stage == 'compose':
        output = args.work/'c14.csv'
        if output.exists():
            raise FileExistsError(output)
        for name, inputs in [('raw_avg', ['raw2026', 'raw2027', 'raw2028']),
                             ('ctx_avg', ['ctx2026', 'ctx2027', 'ctx2028'])]:
            values = [member(n) for n in inputs]
            save_member(name, np.clip(np.column_stack([v[0] for v in values]).mean(1), 0, 100),
                        np.clip(np.column_stack([v[1] for v in values]).mean(1), 0, 100))
        base = [member(n) for n in ('raw_avg', 'tecf2026', 'gbdt')]
        p = np.column_stack([v[0] for v in base])
        pt = np.column_stack([v[1] for v in base])
        weights = fit_weights(p, y, True)
        (args.work/'teacher_weights.json').write_text(json.dumps(weights.tolist())+'\n')
        teacher = .5*np.clip(apply(p, weights, True), 0, 100)+.5*member('ctx_avg')[0]
        np.save(args.work/'teacher.npy', teacher)
        blended = pool[KEYS+['seen']].copy()
        blended['pred'] = np.clip(apply(pt, weights, True), 0, 100)
        blended.to_csv(args.work/'c11_new.csv', index=False)
        reread = pd.read_csv(args.work/'c11_new.csv', dtype={'Zip': str}).set_index(KEYS)['pred']
        prediction = reread.reindex(test_keys).to_numpy(float).copy()
        june = history[history.m == 6].set_index('Zip')[TARGET]
        seen = pool.seen.to_numpy()
        prediction[seen] = june.reindex(pool.Zip[seen]).to_numpy(float)-1.0
        c11 = make_submission(sample, pool, prediction)
        c11.to_csv(args.work/'c11.csv', index=False, lineterminator='\n')
        from seen import probit, match_probit
        parsed = pd.read_csv(args.work/'c11.csv', dtype={'Zip': str}, float_precision='round_trip')
        ys = june.reindex(parsed.Zip[seen]).to_numpy(float)
        a = match_probit(ys, parsed.loc[seen, TARGET].mean())
        shaped = iter(probit(ys, a))
        lines = (args.work/'c11.csv').read_bytes().splitlines(keepends=True)
        result = [lines[0]]
        for i, line in enumerate(lines[1:]):
            if seen[i]:
                body = line.rstrip(b'\r\n')
                result.append(body.rsplit(b',', 1)[0]+b','+format(float(next(shaped)), '.17g').encode()+line[len(body):])
            else:
                result.append(line)
        (args.work/'c13.csv').write_bytes(b''.join(result))
        c13 = pd.read_csv(args.work/'c13.csv', dtype={'Zip': str})
        c14_new = .5*c13.loc[~seen, TARGET].to_numpy(float)+.5*member('ctx_avg')[1][~seen]
        write_new_rows(args.work/'c13.csv', output, dict(zip(map(tuple, new[KEYS].to_numpy()), c14_new)))
        (args.work/'compose.json').write_text(json.dumps({'c11_weights': weights.tolist(), 'seen_a': a}, indent=2)+'\n')
    elif args.stage == 'kumo':
        output = args.work/'kumo_new.csv'
        if output.exists():
            raise FileExistsError(output)
        import torch
        from models import kumo_predict
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        checkpoint = args.assets/'kumo/large/regressor.pt'
        assert sha256(checkpoint) == recipe['kumo']['checkpoint_sha256']
        import sdm
        native_root = Path(sdm.__file__).resolve().parent.parent
        for path, expected in recipe['kumo']['source_files'].items():
            assert sha256(native_root/path) == expected, (path, 'Installed structured-data-models source differs')
        pred = kumo_predict(pool, july, new, checkpoint, args.device)
        frame = new[KEYS].copy()
        frame['pred'] = pred
        frame.to_csv(output, index=False)
    elif args.stage == 'c16':
        output = args.work/'c16.csv'
        if output.exists():
            raise FileExistsError(output)
        import csv
        points = pd.read_csv(args.work/'kumo_new.csv', dtype={'Zip': str}, float_precision='round_trip').set_index(KEYS).pred
        with (args.work/'c14.csv').open(newline='') as stream:
            rows = list(csv.reader(stream))[1:]
        updates = {tuple(r[:2]): .75*float(r[2])+.25*float(points.loc[tuple(r[:2])])
                   for r in rows if tuple(r[:2]) in points.index}
        write_new_rows(args.work/'c14.csv', output, updates)
    elif args.stage == 'tarte':
        output = args.work/'frozen_prediction.npz'
        if output.exists():
            raise FileExistsError(output)
        import torch
        from tarte import train_infer
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        fasttext_path = args.assets/'fasttext/cc.en.300.bin'
        assert sha256(fasttext_path) == recipe['tarte']['fasttext_sha256']
        teacher = np.load(args.work/'teacher.npy', allow_pickle=False)
        assert teacher.shape == y.shape and np.isfinite(teacher).all()
        train_infer(july, new, y-teacher, fasttext_path, recipe['tarte']['architecture'], args.work)
    elif args.stage == 'c17':
        output = args.work/'submission.csv'
        if output.exists():
            raise FileExistsError(output)
        add_correction(args.work/'c16.csv', args.work/'frozen_prediction.npz', output)
        validate_submission(sample, pd.read_csv(output, dtype={'Zip': str, 'State': str}))
    print(json.dumps({'stage': args.stage, 'status': 'done', 'work': str(args.work)}))


if __name__ == '__main__':
    main()
