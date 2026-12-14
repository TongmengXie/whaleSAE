"""Render activation-blind choice panels and labeled discovery examples from frozen codes."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram
import soundfile as sf
import torch


def main(run, out):
    out.mkdir(parents=True, exist_ok=False)
    config=json.loads((run/'config.json').read_text())
    with (run/config['manifest']).open() as f:
        rows=list(csv.DictReader(f))
    ids=[r['sample_id'] for r in rows]
    codes, decoders={},{}
    for v in config['views']:
        s=v['seed']
        with np.load(run/v['file']) as cache:
            lookup={k:i for i,k in enumerate(cache['sample_id'])}
            codes[s]=cache['codes'][[lookup[k] for k in ids]]
        d=torch.load(run/f'seed{s}.pt',map_location='cpu',weights_only=True)['model']['decoder'].numpy()
        decoders[s]=d/np.linalg.norm(d,axis=1,keepdims=True)
    anchor=29
    paths=np.array([r['audio_path'] for r in rows])
    splits=np.array([r['split'] for r in rows])
    z=codes[anchor]
    rng=np.random.RandomState(47)
    support=np.sum([(z[paths==p]>0).any(0) for p in sorted(set(paths[splits=='train']))],axis=0)
    eligible=np.flatnonzero(support>=10)
    eligible=eligible[eligible!=215]
    count=(z[splits=='train'][:,eligible]>0).sum(0)
    selected=[int(rng.choice(b)) for b in np.array_split(eligible[np.argsort(count,kind='stable')],3)]
    ledger=[]
    stats=[]
    for idx in selected:
        related={s:int(np.argmax(d@decoders[anchor][idx])) for s,d in decoders.items() if s!=anchor}
        for split,n in [('train',4),('validation',5)]:
            candidates=[]
            for path in sorted(set(paths[splits==split])):
                keys=np.flatnonzero(paths==path)
                audio,rate=sf.read(path,always_2d=True)
                mono=audio.mean(1)
                hop=768/44100
                centers=np.rint((np.arange(len(keys))+.5)*hop*rate).astype(int)
                radius=round(.15*rate)
                safe=np.flatnonzero((centers>=radius)&(centers+radius<len(mono)))
                if not len(safe): continue
                peak=safe[z[keys[safe],idx].argmax()]
                if z[keys[peak],idx]<=0: continue
                options=safe[(abs(safe-peak)>=9)&(z[keys[safe],idx]==0)]
                if not len(options): continue
                def level(i):
                    t=centers[i]; r=round(.5*hop*rate)
                    return 10*np.log10(np.mean(mono[t-r:t+r]**2)+1e-15)
                other=min(options,key=lambda j:abs(level(j)-level(peak)))
                candidates.append((path,keys,mono,rate,centers,radius,peak,other))
            if not candidates: continue
            picks=rng.permutation(len(candidates))[:n]
            fig,axes=plt.subplots(len(picks),2,figsize=(8,1.6*len(picks)),squeeze=False)
            for number,choice in enumerate(picks):
                path,keys,mono,rate,centers,radius,peak,other=candidates[choice]
                positions=[peak,other]
                if split=='validation' and rng.randint(2): positions.reverse()
                for col,i in enumerate(positions):
                    ax=axes[number,col]
                    fragment=mono[centers[i]-radius:centers[i]+radius]
                    hz,t,power=spectrogram(fragment,rate,nperseg=256,noverlap=192,scaling='spectrum')
                    ax.pcolormesh(t-.15,hz/1000,10*np.log10(power+1e-15),vmin=-100,vmax=-40,shading='auto')
                    ax.set_ylim(0,20);ax.axvline(0,color='white',ls=':',lw=.7)
                    ax.set_title(f'{number+1} {"AB"[col]}',fontsize=9)
                    ledger.append(dict(feature=idx,split=split,pair=number+1,side='AB'[col],
                                       sample=ids[keys[i]],active=bool(i==peak)))
                if split=='validation':
                    for s,j in related.items():
                        a,b=codes[s][keys[[peak,other]],j]
                        stats.append(dict(feature=idx,seed=s,match=j,cos=float(decoders[s][j]@decoders[anchor][idx]),
                                          pair=number+1,concordance=float((a>b)+.5*(a==b))))
            fig.suptitle(f'Feature {idx} · '+('A active / B silent' if split=='train' else 'blind A / B')+' · centre frame at 0 s')
            fig.tight_layout()
            fig.savefig(out/f'{idx}-{split}.png',dpi=110);plt.close(fig)
    (out/'key.json').write_text(json.dumps(ledger,indent=2))
    (out/'seed_matches.json').write_text(json.dumps(stats,indent=2))
    print(selected,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args();main(args.run,args.out)
