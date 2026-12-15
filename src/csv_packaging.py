"""Submission CSV writing."""
import csv
import hashlib
import io
from pathlib import Path


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def write_new_rows(anchor, destination, updates):
    raw = Path(anchor).read_bytes().splitlines(keepends=True)
    rows = list(csv.reader(io.StringIO(b''.join(raw).decode('utf-8'))))
    assert rows[0] == ['Zip', 'State', 'AffordabilityPercentageTrue'] and len(rows) == 8535
    output, count = [raw[0]], 0
    for index, row in enumerate(rows[1:], start=1):
        key = tuple(row[:2])
        if key not in updates:
            output.append(raw[index])
        else:
            point = float(updates[key])
            assert 0 <= point <= 100
            newline = b'\r\n' if raw[index].endswith(b'\r\n') else b'\n'
            output.append(f'{row[0]},{row[1]},{point:.17g}'.encode('utf-8')+newline)
            count += 1
    assert count == len(updates) == 1704
    Path(destination).write_bytes(b''.join(output))


def add_correction(anchor, prediction_npz, destination):
    import numpy as np
    arrays = np.load(prediction_npz, allow_pickle=False)
    keys, values = arrays['new_keys'], arrays['correction']
    assert keys.shape == (1704, 2) and values.shape == (1704,) and np.isfinite(values).all()
    delta = dict(zip(map(tuple, keys), values))
    assert len(delta) == 1704
    with Path(anchor).open(newline='') as stream:
        rows = list(csv.reader(stream))[1:]
    updates = {tuple(row[:2]): min(100.0, max(0.0, float(row[2])+0.25*float(delta[tuple(row[:2])])))
               for row in rows if tuple(row[:2]) in delta}
    write_new_rows(anchor, destination, updates)
