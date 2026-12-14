"""Recording-held-out five-click timing control. Uses endpoints only during encoding."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import xlrd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from annotated_clicks import encode
from vampnet.interface import Interface

SEEDS=(17,29,43)
BINS=6


def digest(path):
    with path.open('rb') as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
        return h.hexdigest()


def read_source(wav):
    sheet=xlrd.open_workbook(str(wav.with_suffix('.xls'))).sheet_by_index(0)
    rows=[]
    profile=[]
    with sf.SoundFile(wav) as audio:
        rate=audio.samplerate
        for n in range(sheet.nrows):
            t=[x for x in sheet.row_values(n) if x!='']
            if not t: continue
            if not all(isinstance(v,float) for v in t) or np.any(np.diff(t)<=0) or min(t)<0 or max(t)>=len(audio)/rate:
                raise ValueError(f'Invalid annotation in {wav.stem} row {n+1}: {t}')
            for v in t:
                k=round(v*rate)
                width=round(.001*rate)
                if k<51*width or k+51*width>=len(audio):continue
                audio.seek(k-51*width)
                x=audio.read(102*width,always_2d=True)
                profile.append(np.abs(x).reshape(51,2*width,-1).max(axis=(1,2)))
            if len(t)==5:
                delta=round((2*t[1]-t[0]-t[2])*1000,3)
                if abs(delta)>2:rows.append((n+1,t,int(delta>0)))
    lag=2*np.argmax(np.median(profile,axis=0))-50
    return rows,int(lag)


def fit_score(x,y,train,test):
    scaler=StandardScaler().fit(x[train])
    a=scaler.transform(x[train])
    b=scaler.transform(x[test])
    # Normalize mean training vector energy so regularization is comparable across widths.
    norm=max(np.sqrt(np.square(a).sum(1).mean()),1e-8)
    model=LogisticRegression(C=10,class_weight='balanced',max_iter=500).fit(a/norm,y[train])
    return model.decision_function(b/norm)


@torch.inference_mode()
def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    net=Interface(coarse_ckpt=a.models/'coarse.pth',codec_ckpt=a.models/'codec.pth',device='cpu').eval()
    ck={s:torch.load(a.run/f'seed{s}.pt',weights_only=True) for s in SEEDS}
    rows=[]; sources=[]; views={k:[] for k in ['raw',*map(str,SEEDS)]}
    with Path('assets/mapping/rhythm_source_ids.csv').open() as manifest:
        stems=[r['recording'] for r in csv.DictReader(manifest)]
    files=[(Path('assets/mapping/source') if s=='CETI22-027' else a.sources)/(s+'.WAV') for s in stems]
    for wav in files:
        events,lag=read_source(wav)
        sources.append(dict(id=wav.stem,wav_sha256=digest(wav),xls_sha256=digest(wav.with_suffix('.xls')),
                            median_peak_lag_ms=lag,eligible=len(events)))
        if abs(lag)>4:continue
        with sf.SoundFile(wav) as audio:
            rate=audio.samplerate
            for n,t,label in events:
                start=max(0,round((t[0]-.5)*rate));audio.seek(start)
                samples=audio.read(round((t[-1]+.5)*rate)-start,dtype='float32',always_2d=True)
                h=encode(net,samples,rate)
                hop=net.codec.hop_length/net.codec.sample_rate
                idx=np.floor((np.array([t[0],t[-1]])-start/rate)/hop).astype(int)
                h=h[idx[0]:idx[1]+1]
                if len(h)<BINS:continue
                bounds=np.array_split(np.arange(len(h)),BINS)
                matrices={'raw':h}
                for s,f in ck.items():
                    m=f['model']
                    val,ind=F.linear(h/f['scale']-m['bias'],m['encoder.weight'],m['encoder.bias']).relu().topk(32)
                    matrices[str(s)]=torch.zeros(len(h),len(m['decoder'])).scatter_(1,ind,val)
                for name,v in matrices.items():views[name].append(torch.stack([v[b].mean(0) for b in bounds]).numpy())
                sig=samples[round(t[0]*rate)-start:round(t[-1]*rate)-start].mean(1)
                rows.append(dict(recording=wav.stem,row=n,label=label,span=t[-1]-t[0],level=float(10*np.log10(np.mean(sig**2)+1e-15)),ici_ms=np.round(np.diff(t)*1000,2).tolist()))
    (a.out/'sources.json').write_text(json.dumps(sources,indent=2))
    (a.out/'codas.json').write_text(json.dumps(rows,indent=2))
    views={k:np.stack(v) for k,v in views.items()}
    np.savez_compressed(a.out/'binned.npz',**views)
    y=np.array([r['label'] for r in rows]);groups=np.array([r['recording'] for r in rows])
    blind=np.array([[r['span'],r['level']] for r in rows])
    with (a.out/'scores.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['recording','positive','negative','method','balanced_accuracy','auc'])
        for g in sorted(set(groups)):
            tr=groups!=g;te=~tr
            models={'majority':np.full(te.sum(),1 if y[tr].mean()>=.5 else -1),'span_level':fit_score(blind,y,tr,te)}
            for k,x in views.items():
                models[k+'_ordered']=fit_score(x.reshape(len(x),-1),y,tr,te)
                models[k+'_pooled']=fit_score(x.mean(1),y,tr,te)
            for k,p in models.items():
                both=len(set(y[te]))==2
                w.writerow([g,int(y[te].sum()),int((1-y[te]).sum()),k,balanced_accuracy_score(y[te],p>0) if both else '',roc_auc_score(y[te],p) if both else ''])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('run','models','sources','out'):p.add_argument(k,type=Path)
    torch.set_num_threads(2);main(p.parse_args())
