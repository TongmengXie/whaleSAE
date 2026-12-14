"""Screen all frozen features using source-defined coda spans in one mapped recording."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.stats import rankdata
from torch.nn import functional as F

from annotated_clicks import encode
from wham_smoke import checksum


def rank_norm(x):
    ranks=np.apply_along_axis(rankdata,0,x)
    ranks-=ranks.mean(0)
    return ranks/np.maximum(np.linalg.norm(ranks,axis=0),1e-12)


@torch.inference_mode()
def main(run, models, bundle, out):
    from vampnet.interface import Interface
    with (bundle/'recordings.csv').open() as f:
        recording,=list(csv.DictReader(f))
    if checksum(Path(recording['audio_path']),'sha256')!=recording['audio_sha256']:
        raise ValueError('Waveform fingerprint mismatch')
    groups=defaultdict(list)
    with (bundle/'clicks.csv').open() as f:
        for r in csv.DictReader(f):
            if r['recording_id']!=recording['recording_id'] or not r['coda_id']:
                raise ValueError('Missing source group')
            groups[r['coda_id']].append(float(r['click_time_s']))
    config=json.loads((run/'config.json').read_text())
    checkpoints={v['seed']:torch.load(run/f"seed{v['seed']}.pt",weights_only=True,map_location='cpu') for v in config['views']}
    for name, digest in [('codec','478875644e1591ea771903c18e8b71c7'),('coarse','0c1194ac517cd969aee295a362f60761')]:
        if checksum(models/(name+'.pth'),'md5')!=digest: raise ValueError(name)
    net=Interface(coarse_ckpt=models/'coarse.pth',codec_ckpt=models/'codec.pth',device='cpu').eval()
    dt=net.codec.hop_length/net.codec.sample_rate
    summaries={s:[] for s in checkpoints}
    descriptors=[]
    meta=[]
    for group,ts in sorted(groups.items(),key=lambda item:min(item[1])):
        times=np.sort(ts)
        # Reuse the established temporal halves and omit padding crossing their guard.
        if times[-1]+.5<158: split='discovery'
        elif times[0]-.5>=162: split='evaluation'
        else: continue
        with sf.SoundFile(recording['audio_path']) as f:
            rate=f.samplerate
            start=max(0,int((times[0]-.5)*rate))
            f.seek(start)
            y=f.read(int((times[-1]+.5)*rate)-start,dtype='float32',always_2d=True)
        frames=encode(net,y,rate)
        bounds=np.floor((times[[0,-1]]-start/rate)/dt).astype(int)
        h=frames[bounds[0]:bounds[1]+1]
        if not len(h) or not h.isfinite().all(): raise ValueError(group)
        sig=y[round(times[0]*rate)-start:round(times[-1]*rate)-start].mean(1)
        ici=np.diff(times)
        descriptors.append([len(ts),times[-1]-times[0],np.median(ici),np.std(ici)/np.mean(ici),
                            10*np.log10(np.mean(sig**2)+1e-15)])
        meta.append(dict(coda=group,split=split,times=times.tolist()))
        for s,ck in checkpoints.items():
            m=ck['model']
            v,i=F.linear(h/ck['scale']-m['bias'],m['encoder.weight'],m['encoder.bias']).relu().topk(32)
            summaries[s].append(torch.zeros(len(h),len(m['decoder'])).scatter_(1,i,v).mean(0).numpy())
    out.mkdir(exist_ok=False,parents=True)
    names=['click_count','click_span_s','median_ici_s','ici_cv','level_db']
    x=np.array(descriptors)
    train=np.array([r['split']=='discovery' for r in meta])
    np.savez_compressed(out/'coda_readouts.npz',**{str(s):v for s,v in summaries.items()})
    (out/'codas.json').write_text(json.dumps([dict(r,**dict(zip(names,row))) for r,row in zip(meta,x)],indent=2))
    with (out/'features.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','feature','discovery_active_codas','evaluation_active_codas','discovery_descriptor','discovery_rho','evaluation_rho','evaluation_level_rho'])
        for s,vec in summaries.items():
            z=np.stack(vec)
            disc=rank_norm(z[train]).T @ rank_norm(x[train])
            rep=rank_norm(z[~train]).T @ rank_norm(x[~train])
            for i,j in enumerate(np.abs(disc).argmax(1)):
                n1,n2=np.count_nonzero(z[train,i]),np.count_nonzero(z[~train,i])
                w.writerow([s,i,n1,n2,names[j] if n1 else '',disc[i,j] if n1 else '',rep[i,j] if n1 and n2 else '',rep[i,-1] if n2 else ''])
    print('discovery',sum(train),'evaluation',sum(~train),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','models','bundle','out'): p.add_argument(key,type=Path)
    a=p.parse_args();torch.set_num_threads(2);main(a.run,a.models,a.bundle,a.out)
