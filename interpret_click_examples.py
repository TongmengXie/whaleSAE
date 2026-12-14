"""Generate acoustic discovery summaries or score fixed description heuristics."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def examples(report, events):
    protocol = json.loads((report/'protocol.json').read_text())
    dt = protocol['hop_samples'] / protocol['codec_rate']
    tile_len = protocol['tile_seconds']
    groups = defaultdict(list)
    for row in read(events):
        groups[row['recording_id'], row['coda_id']].append(float(row['click_time_s']))
    by_frame = defaultdict(list)
    for (rid, coda), times in groups.items():
        times.sort()
        for i,t in enumerate(times):
            tile = int(t // tile_len)*tile_len
            by_frame[rid,tile,int((t-tile)//dt)].append((coda,i,len(times), times[0],times[-1]))
    result = []
    for row in read(report/'pairs.csv'):
        tile = float(row['tile_start_s'])
        matches = by_frame[row['recording_id'],tile,int(row['positive_frame'])]
        if len(matches)!=1:
            continue
        coda,i,n,begin,end = matches[0]
        # Fixed two-second gap around the 160 s midpoint of annotated activity.
        if tile+tile_len<=158 and end<158:
            split='discovery'
        elif tile>=162 and begin>=162:
            split='evaluation'
        else:
            continue
        for side in ('positive','control'):
            click = side=='positive'
            item=dict(level=float(row['level_db_'+side]), marked=int(click),
                      first=int(click and i==0),last=int(click and i==n-1),
                      interior=int(click and 0<i<n-1),split=split,coda=coda,
                      time=tile+int(row[side+'_frame'])*dt)
            for s in protocol['features']:
                item[s]=float(row['sae_'+s+'_'+side])
            result.append(item)
    return result


def matrix(rows, names):
    return np.array([[r[k] for k in names] for r in rows],float)


def correlation(x,y):
    if np.std(x)==0 or np.std(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def main(args):
    rows=examples(args.report,args.events)
    train=[r for r in rows if r['split']=='discovery']
    if args.rules is None:
        for s in ('17','29','43'):
            for term in ['level','marked','first','interior','last']:
                print(s,term,correlation(matrix(train,[term]).ravel(),matrix(train,[s]).ravel()))
            print('top examples',sorted(train,key=lambda r:r[s],reverse=True)[:2])
        return
    test=[r for r in rows if r['split']=='evaluation']
    for rule in json.loads(args.rules.read_text()):
        s=rule['seed']
        y=matrix(test,[s]).ravel()
        def predict(names):
            x=matrix(train,names)
            coeff=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),matrix(train,[s]),rcond=None)[0]
            return (np.column_stack([np.ones(len(test)),matrix(test,names)])@coeff).ravel()
        pred=predict(rule['terms'])
        level=predict(['level'])
        marked=predict(['marked'])
        print(json.dumps(dict(seed=s,n_discovery=len(train),n_eval=len(test),
                              eval_codas=len({r['coda'] for r in test}),
                              r=correlation(pred,y),marked_r=correlation(marked,y),level_r=correlation(level,y),
                              mse=np.mean((y-pred)**2),level_mse=np.mean((y-level)**2),
                              evaluation_nonzero=int(np.count_nonzero(y)))))
        

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    p.add_argument('events',type=Path)
    p.add_argument('--rules',type=Path)
    main(p.parse_args())
