"""Validation-only acoustic screen and decoder agreement for every SAE feature."""
import json
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from autointerp import PROXIES, descriptors, normalize
from wham_poc import load


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(run, out):
    out.mkdir(exist_ok=True, parents=True)
    matrices, splits = load(run/'config.json')
    config = json.loads((run/'config.json').read_text())
    with (run/config['manifest']).open() as f:
        manifest = list(csv.DictReader(f))
    paths = sorted({r['audio_path'] for r in manifest if r['split']=='validation'})
    np.random.RandomState(19).shuffle(paths)
    clips = [sorted([i for i,r in enumerate(manifest) if r['audio_path']==p and splits[i]=='validation'],
                    key=lambda i:int(manifest[i]['sample_id'].rsplit('/',1)[1])) for p in paths]
    proxies = [normalize(descriptors(Path(p),len(ids))) for p,ids in zip(paths,clips)]
    half = len(clips)//2
    seeds = [v['seed'] for v in config['views']]
    dictionaries, atlas, winners = {}, {}, {}
    for seed,z in zip(seeds,matrices):
        d = torch.load(run/('seed%d.pt'%seed),map_location='cpu',weights_only=True)['model']['decoder'].numpy()
        dictionaries[seed] = d/np.linalg.norm(d,axis=1,keepdims=True)
        variations = np.array([np.ptp(z[idx],axis=0)>0 for idx in clips])
        signals = [normalize(z[idx]) for idx in clips]
        corr = np.array([s.T@p for s,p in zip(signals,proxies)])
        shift = np.array([s.T@np.roll(p,len(p)//2,axis=0) for s,p in zip(signals,proxies)])
        discovery = corr[:half].mean(0)
        winners[seed] = discovery.argmax(axis=0)
        rows = []
        for i in range(d.shape[0]):
            j = np.abs(discovery[i]).argmax()
            sign = np.sign(discovery[i,j])
            rep = corr[half:,i,j]
            control = shift[half:,i,j].mean()
            candidate = (abs(discovery[i,j])>=.2 and sign*rep.mean()>=.2 and
                         sum(sign*rep>0)>=np.ceil(.8*len(rep)) and sign*(rep.mean()-control)>=.1)
            row = dict(seed=seed,feature=i,proxy=PROXIES[j],sign=int(sign),
                       replication_variable_clips=variations[half:,i].sum(),
                       status='candidate' if candidate else 'unresolved')
            for k,name in enumerate(PROXIES):
                row[name+'_discovery_r']=discovery[i,k]
                row[name+'_replication_r']=corr[half:,i,k].mean()
                row[name+'_shift_r']=shift[half:,i,k].mean()
            rows.append(row)
        atlas[seed]=rows
    pairs=[]
    for a,b in combinations(seeds,2):
        cosine=dictionaries[a]@dictionaries[b].T
        for s,t,mat in [(a,b,cosine),(b,a,cosine.T)]:
            match=mat.argmax(1)
            reverse=mat.argmax(0)
            for i,j in enumerate(match):
                row=atlas[s][i]
                row['nearest_feature_'+str(t)]=j
                row['nearest_cos_'+str(t)]=mat[i,j]
                row['reciprocal_'+str(t)]=int(reverse[j]==i)
        for k,name in enumerate(PROXIES):
            i,j=winners[a][k],winners[b][k]
            pairs.append(dict(proxy=name,seed_a=a,feature_a=i,seed_b=b,feature_b=j,
                              signed_decoder_cosine=cosine[i,j],absolute_decoder_cosine=abs(cosine[i,j])))
    for seed in seeds:
        write(out/('features_%d.csv'%seed),atlas[seed])
    write(out/'proxy_seed_pairs.csv',pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    main(a.run,a.out)
