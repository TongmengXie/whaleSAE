"""Assess dictionary and activation agreement on clip-aligned validation frames."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def main(run, longer, dest):
    with (run/'manifest.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['split']=='validation']
    with np.load(run/'activations.npz') as data:
        lookup = {s:i for i,s in enumerate(data['sample_id'])}
        x = torch.tensor(data['H'][[lookup[r['sample_id']] for r in rows]])
    clips = np.array([r['audio_path'] for r in rows])
    snapshots = {}
    for epoch in (25, 50, 100):
        for seed in (17,29,43):
            path = (longer if epoch==100 else run)/('seed%d-epoch%03d.pt'%(seed,epoch))
            if not path.exists():
                continue
            ck = torch.load(path, weights_only=True, map_location='cpu')
            model = ck['model']
            scores = F.linear(x/ck['scale']-model['bias'], model['encoder.weight'],
                              model['encoder.bias']).relu()
            values, indices = scores.topk(ck['k'])
            z = torch.zeros_like(scores).scatter_(1,indices,values)
            snapshots[epoch,seed] = F.normalize(model['decoder']),z
    with dest.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['epoch_a','seed_a','epoch_b','seed_b','mean_decoder_cos','mean_clip_activation_r','variable_feature_clip_pairs'])
        for a,b in combinations(snapshots,2):
            if a[0]!=b[0] and a[1]!=b[1]:
                continue
            for src,tgt in ((a,b),(b,a)):
                d,z=snapshots[src]
                d2,z2=snapshots[tgt]
                ids=(d@d2.T).argmax(1) if src[1]!=tgt[1] else torch.arange(len(d))
                corr=[]
                n=0
                for clip in np.unique(clips):
                    u=z[clips==clip]
                    v=z2[clips==clip][:,ids]
                    u=u-u.mean(0)
                    v=v-v.mean(0)
                    den=u.norm(dim=0)*v.norm(dim=0)
                    ok=den>0
                    if ok.any():
                        corr.append(((u*v).sum(0)[ok]/den[ok]).mean().item())
                        n+=int(ok.sum())
                w.writerow([*src,*tgt,(d*d2[ids]).sum(1).mean().item(),np.mean(corr),n])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('run','longer','dest'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    main(args.run,args.longer,args.dest)
