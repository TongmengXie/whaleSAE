import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wham_poc import load, evaluate


class Smoke(unittest.TestCase):
    def test_cached_shared_factor(self):
        rng = np.random.RandomState(42)
        ids = np.array(['clip%d' % i for i in range(300)])
        shared = rng.normal(size=(300, 1))
        splits = ['train'] * 180 + ['validation'] * 60 + ['test'] * 60
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / 'manifest.csv').open('w') as stream:
                writer = csv.writer(stream)
                writer.writerow(['sample_id', 'source_id', 'recording_session', 'clip_group',
                                 'split', 'label_source', 'audio_path'])
                writer.writerows((i, '', '', i, s, '', '') for i, s in zip(ids, splits))
            config = dict(model='Project-CETI/wham', manifest='manifest.csv', views=[],
                          revision='synthetic', hook='synthetic', preprocessing='none',
                          training_overlap='synthetic', sae_config='synthetic')
            for seed in range(3):
                order = rng.permutation(len(ids))
                codes = np.column_stack([shared, rng.normal(size=len(ids))])[order]
                path = root / ('view%d.npz' % seed)
                np.savez(str(path), sample_id=ids[order], codes=codes)
                config['views'].append(dict(file=path.name, shape=list(codes.shape),
                                            dtype=str(codes.dtype), seed=seed,
                                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            path = root / 'config.json'
            path.write_text(json.dumps(config))
            matrices, labels = load(path)
            results = list(evaluate(matrices, labels, 'validation'))
            self.assertEqual(len(results), 12)
            for _, _, control, r2 in results:
                self.assertTrue(r2 > .9 if control == 'matched' else r2 < .2)
            config['views'][0]['sha256'] = 'corrupt'
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Checksum'):
                load(path)
