"""Compare single-feature loudness readouts on the frozen validation halves."""
import csv
from pathlib import Path
import json
import argparse

import numpy as np
from autointerp import descriptors, normalize


def compare(run, output):
    config = json.loads((run/'config.json').read_text())
    with (run/config['manifest']).open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['split']=='validation']
    paths = sorted({r['audio_path'] for r in rows})
    np.random.RandomState(19).shuffle(paths)
    with np.load(run/'activations.npz') as cache:
        lookup = {key:i for i,key in enumerate(cache['sample_id'])}
        h = cache['H']
    indices, targets = [], []
    for path in paths:
        keys = sorted([r['sample_id'] for r in rows if r['audio_path']==path],
                      key=lambda s:int(s.rsplit('/',1)[1]))
        indices.append([lookup[key] for key in keys])
        targets.append(normalize(descriptors(Path(path),len(keys))[:,0]))
    methods = [('raw_coordinate','',h)]
    for view in config['views']:
        seed = view['seed']
        with np.load(run/view['file']) as cache:
            order = np.array([lookup[k] for k in cache['sample_id']])
            if not np.array_equal(np.sort(order), np.arange(len(h))):
                raise ValueError('Unaligned codes')
            codes = cache['codes'][np.argsort(order)]
            methods.append(('SAE',seed,codes))
        rng = np.random.RandomState(seed)
        projection = rng.standard_normal((h.shape[1],codes.shape[1])).astype('float32')
        methods.append(('random_projection',seed,h @ projection))
    with output.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['method','seed','feature','discovery_r','clip','replication_r'])
        for method,seed,z in methods:
            r=np.array([normalize(z[idx]).T @ t for idx,t in zip(indices,targets)])
            half=len(paths)//2
            disc=r[:half].mean(axis=0)
            winner=disc.argmax()
            for path,score in zip(paths[half:],r[half:,winner]):
                writer.writerow([method,seed,winner,disc[winner],Path(path).name,score])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    compare(a.run,a.output)
