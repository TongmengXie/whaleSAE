"""Offline, rank-one regularized multiset CCA for three cached WhAM SAE views."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def load(config):
    meta = json.loads(config.read_text())
    if meta['model'] != 'Project-CETI/wham':
        raise ValueError('Expected WhAM codes')
    for field in ('revision', 'hook', 'preprocessing', 'training_overlap', 'sae_config'):
        if not meta[field]:
            raise ValueError('Missing ' + field)
    with (config.parent / meta['manifest']).open() as stream:
        rows = list(csv.DictReader(stream))
    ids = [r['sample_id'] for r in rows]
    splits = np.array([r['split'] for r in rows])
    if not all(ids) or len(set(ids)) != len(ids) or set(splits) != {'train', 'validation', 'test'}:
        raise ValueError('Expected unique IDs and three populated splits')
    for field in ('recording_session', 'source_id', 'clip_group'):
        groups = {}
        for r in rows:
            if not (r['recording_session'] or r['source_id'] or r['clip_group']):
                raise ValueError('Missing split group')
            group = r[field]
            if group and groups.setdefault(group, r['split']) != r['split']:
                raise ValueError('Split leakage in ' + field)
    views = meta['views']
    if len(views) != 3 or len({v['seed'] for v in views}) != 3:
        raise ValueError('Expected three distinct SAE seeds')
    matrices = []
    for v in views:
        path = config.parent / v['file']
        with path.open('rb') as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(1048576), b''):
                digest.update(block)
        if digest.hexdigest() != v['sha256']:
            raise ValueError('Checksum mismatch for ' + str(path))
        with np.load(str(path), allow_pickle=False) as data:
            keys = data['sample_id'].tolist()
            z = data['codes']
        if len(keys) != len(ids) or set(keys) != set(ids):
            raise ValueError('Unmatched sample IDs')
        if (z.ndim != 2 or z.shape[0] != len(keys) or list(z.shape) != v['shape']
                or str(z.dtype) != v['dtype'] or z.dtype.kind not in 'fiu' or not np.isfinite(z).all()):
            raise ValueError('Invalid code matrix')
        index = {key: i for i, key in enumerate(keys)}
        matrices.append(z[[index[key] for key in ids]])
    return matrices, splits


def evaluate(matrices, splits, subset, components=1):
    train = splits == 'train'
    held = splits == subset
    whitened = []
    for z in matrices:
        centered = z.astype(float) - z[train].mean(axis=0, dtype=float)
        scale = centered[train].std(axis=0)
        x = centered[:, scale > 0] / scale[scale > 0]
        _, s, vt = np.linalg.svd(x[train], full_matrices=False)
        if not len(s) or not s[0]:
            raise ValueError('Constant training view')
        rank = min(32, sum(s > s[0] * 1e-10))
        whitened.append(x.dot(vt[:rank].T) / np.sqrt(s[:rank]**2 / train.sum() + 0.01))
    joined = np.column_stack(whitened)[train]
    cross = joined.T.dot(joined) / train.sum()
    offset = 0
    for x in whitened:
        end = offset + x.shape[1]
        cross[offset:end, offset:end] = 0
        offset = end
    directions = np.linalg.eigh(cross)[1][:, ::-1]
    for component in range(min(components, min(x.shape[1] for x in whitened))):
        direction = directions[:, component]
        chunks = np.split(direction, np.cumsum([x.shape[1] for x in whitened])[:-1])
        scores = [x.dot(w) for x, w in zip(whitened, chunks)]
        permutation = np.random.RandomState(19).permutation(held.sum())
        for i, source in enumerate(scores):
            for j, target in enumerate(scores):
                if i == j:
                    continue
                a, b = source[train], target[train]
                slope = a.dot(b) / max(a.dot(a), 1e-15)
                prediction = slope * source[held]
                truth = target[held]
                variance = truth.var()
                for control, ref in [('matched', truth), ('shuffled', truth[permutation])]:
                    r2 = 1 - np.mean((prediction - ref)**2) / variance if variance > 1e-14 else None
                    row = (i+1, j+1, control, r2)
                    yield row if components == 1 else (component+1,) + row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--components', type=int, choices=range(1,33), default=1)
    args = parser.parse_args()
    matrices, splits = load(args.config)
    writer = csv.writer(sys.stdout)
    writer.writerow((['component'] if args.components > 1 else []) + ['source_view', 'reference_view', 'matching', args.split + '_r2'])
    writer.writerows(evaluate(matrices, splits, args.split, args.components))
