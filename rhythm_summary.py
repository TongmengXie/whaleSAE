"""Summarize the supported held-out folds and independently selected seed readouts."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def main(root,run):
    scores=[r for r in read(root/'scores.csv') if min(int(r[k]) for k in ('positive','negative'))>=5]
    summary=[]
    for method in sorted({r['method'] for r in scores}):
        group=[r for r in scores if r['method']==method]
        summary.append(dict(method=method,recordings=len(group),macro_auc=np.mean([float(r['auc']) for r in group]),
                            macro_balanced_accuracy=np.mean([float(r['balanced_accuracy']) for r in group])))
    write(root/'probe_summary.csv',summary)
    rows=read(root/'explainer.csv')
    features={int(r['seed']):(int(r['feature']),int(r['time_bin'])-1) for r in rows}
    z=np.load(root/'binned.npz')
    clips=np.array([r['recording'] for r in json.loads((root/'codas.json').read_text())])
    matches=[]
    for a,b in combinations(sorted(features),2):
        ia,ta=features[a];ib,tb=features[b]
        def decoder(s,i):
            return torch.load(run/f'seed{s}.pt',map_location='cpu',weights_only=True)['model']['decoder'][i]
        cos=torch.nn.functional.cosine_similarity(decoder(a,ia),decoder(b,ib),dim=0).item()
        for rec in sorted(set(clips)-{'CETI22-027'}):
            keep=clips==rec
            u=z[str(a)][keep,ta,ia];v=z[str(b)][keep,tb,ib]
            matches.append(dict(seed_a=a,seed_b=b,decoder_cos=cos,recording=rec,codas=int(keep.sum()),
                                activation_rho=spearmanr(u,v)[0] if np.ptp(u) and np.ptp(v) else None))
    write(root/'seed_pairs.csv',matches)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('run',type=Path);a=p.parse_args();main(a.root,a.run)
