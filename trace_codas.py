"""Re-evaluate the matched pilot codas using whole-coda feature activity."""
import argparse
import csv
import json
import re
from pathlib import Path

import fewshot_codas as pilot
import numpy as np

OUT = pilot.OUT.parent / 'whole-trace'
SOURCE = Path('assets/mapping/source/CETI22-027.WAV')


def prepare(models, run):
    import torch
    import soundfile as sf
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    from annotated_clicks import encode
    from vampnet.interface import Interface

    OUT.mkdir(exist_ok=True)
    records = json.loads((pilot.ROOT / 'codas.json').read_text())
    bins = np.load(pilot.ROOT / 'binned.npz')
    events = {}
    with open('assets/mapping/events.csv') as stream:
        for row in csv.DictReader(stream):
            if row['recording_id'] == SOURCE.stem:
                events.setdefault(int(row['coda_id'].split('-')[-1]), []).append(float(row['click_time_s']))
    net = Interface(coarse_ckpt=models/'coarse.pth', codec_ckpt=models/'codec.pth', device='cpu').eval()
    with sf.SoundFile(SOURCE) as audio, torch.inference_mode():
        rate = audio.samplerate
        hop = net.codec.hop_length / net.codec.sample_rate
        for seed, feature, slot in pilot.FEATURES:
            ck = torch.load(run/f'seed{seed}.pt', weights_only=True)
            m = ck['model']
            for stage in ('learn', 'blind'):
                items = json.loads((pilot.OUT/f'{seed}-{stage}.json').read_text())
                fig, axes = plt.subplots(8 if stage=='learn' else 4, 2, figsize=(10,10), sharex=True)
                traces = []
                for i,item in enumerate(items):
                    matches = [(j,r) for j,r in enumerate(records) if r['recording']==SOURCE.stem and
                               r['ici_ms']==item['intervals_ms'] and round(r['level'],1)==item['level_db']]
                    (j,r), = matches
                    t = np.sort(events[r['row']])
                    start = max(0,round((t[0]-.5)*rate))
                    audio.seek(start)
                    samples = audio.read(round((t[-1]+.5)*rate)-start, dtype='float32', always_2d=True)
                    h = encode(net,samples,rate)
                    first,last = np.floor((t[[0,-1]]-start/rate)/hop).astype(int)
                    h = h[first:last+1]
                    val,ind = torch.nn.functional.linear(h/ck['scale']-m['bias'],m['encoder.weight'],m['encoder.bias']).relu().topk(32)
                    z = (val*(ind==feature)).sum(1).numpy()
                    np.testing.assert_allclose(np.array_split(z,6)[slot].mean(),bins[seed][j,slot,feature],atol=1e-4)
                    x = (first+np.arange(len(z)))*hop+start/rate-t[0]
                    traces.append(dict(id=item['id'],row=r['row'],frame_s=x.tolist(),activation=z.tolist(),mean=float(z.mean())))
                    stride = 2 if stage=='learn' else 1
                    ax = axes[i//2*stride,i%2]
                    left=round((t[0]-.05)*rate)-start
                    right=round((t[-1]+.05)*rate)-start
                    hz,s,p = spectrogram(samples[left:right].mean(1),rate,nperseg=256,noverlap=128,scaling='spectrum')
                    use=hz<=20000
                    ax.pcolormesh(s-.05,hz[use]/1000,10*np.log10(p[use]+1e-16),vmin=-95,vmax=-40,shading='auto')
                    ax.set_title(item['id'])
                    if stage=='learn':
                        ax=axes[i//2*2+1,i%2]
                        ax.plot(x,z)
                        ax.set_ylabel('Activation')
                    for click in t-t[0]:
                        ax.axvline(click,color='gray',linestyle=':',linewidth=.7)
                if stage=='learn':
                    for ax in axes[1::2].flat:
                        ax.set_ylim(0,max(.01,max(max(tr['activation']) for tr in traces))*1.05)
                fig.supxlabel('Seconds from first annotated click')
                fig.tight_layout()
                fig.savefig(OUT/f'{seed}-{stage}.png')
                plt.close(fig)
                (OUT/f'{seed}-{stage}.json').write_text(json.dumps(traces))


def score():
    key=next(v.strip().strip('"').strip("'") for k,sep,v in
             (l.strip().removeprefix('export ').partition('=') for l in Path('.env').read_text().splitlines())
             if k.strip()=='OPENROUTER_API' and sep)
    prior=pilot.OUT
    pilot.OUT=OUT
    scores=[]
    for model in pilot.MODELS:
        for seed,feature,_ in pilot.FEATURES:
            for stage in ('learn','blind'):
                path=f'{seed}-{stage}'
                rows=json.loads((prior/f'{path}.json').read_text())
                traces=json.loads((OUT/f'{path}.json').read_text())
                for row,tr in zip(rows,traces):
                    if stage=='learn':
                        row['activation']=round(tr['mean'],5)
                task=('Describe one audible pattern predicting higher mean activation across the whole coda. '
                      'Blue curves show frame activity; vertical dotted lines mark clicks. Abstain if unclear.'
                      if stage=='learn' else 'Apply this frozen rule: '+desc+' . Choose higher whole-coda mean in each pair. Return only four X/Y letters.')
                response=OUT/f'response-{model}-{path}.json'
                spent=sum(json.loads(p.read_text())['usage']['cost'] for d in (prior,OUT) for p in d.glob('response-*.json'))
                if not response.exists() and spent+.055>.4:
                    raise RuntimeError('Combined budget reached')
                answer=pilot.ask(model,task+' Spectrograms show frequency vs seconds. '+json.dumps(rows),
                                 OUT/f'{path}.png',response,key)
                if stage=='learn':
                    desc=answer
                else:
                    choices=re.fullmatch(r'\s*([XY](?:[\s,]*[XY]){3})\s*',answer.strip().splitlines()[-1].strip('* `'))
                    if not choices: raise ValueError(answer)
                    truth=['X' if a['mean']>b['mean'] else 'Y' if b['mean']>a['mean'] else '=' for a,b in zip(traces[::2],traces[1::2])]
                    pred=re.sub(r'[\s,]','',choices[1])
                    scores.append(dict(model=model,seed=seed,feature=feature,description=desc,pred=pred,truth=''.join(truth),correct=sum(a==b for a,b in zip(pred,truth)),eligible=4-truth.count('=')))
                    (OUT/'results.json').write_text(json.dumps(scores,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','score'])
    parser.add_argument('paths',nargs='*',type=Path)
    args=parser.parse_args()
    if args.stage=='prepare': prepare(*args.paths)
    else: score()
