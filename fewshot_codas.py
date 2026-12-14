"""Generate and run a matched text versus text-plus-spectrogram smoke test."""
import argparse
import base64
import csv
import json
import ssl
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import spectrogram

ROOT=Path('autointerp/rhythm-39147559')
OUT=ROOT/'fewshot'
MODELS={'haiku':'anthropic/claude-haiku-5.5','sonnet':'anthropic/claude-sonnet-5.5'}
FEATURES=[('17',1414,1),('29',1645,2),('43',519,1)]


def prepare():
    OUT.mkdir(exist_ok=True)
    records=json.loads((ROOT/'codas.json').read_text())
    activations=np.load(ROOT/'binned.npz')
    events={}
    with open('assets/mapping/events.csv') as stream:
        for r in csv.DictReader(stream):
            events.setdefault(int(r['coda_id'].split('-')[-1]),[]).append(float(r['click_time_s']))
    keys={}
    for seed,feature,slot in FEATURES:
        z=activations[seed][:,slot,feature]
        ids=[i for i,r in enumerate(records) if r['recording']=='CETI22-027']
        rng=np.random.RandomState(122+int(seed))
        pos=rng.permutation([i for i in ids if z[i]>0])[:8]
        zeros={i for i in ids if z[i]==0}
        pairs=[]
        for i in pos:
            j=min(sorted(zeros),key=lambda j:abs(records[i]['level']-records[j]['level']))
            zeros.remove(j);pairs.append([int(i),int(j)])
        for stage,group in [('learn',pairs[:4]),('blind',pairs[4:])]:
            entries=[];truth=''
            fig,axes=plt.subplots(len(group),2,figsize=(8,5.8),squeeze=False)
            for n,pair in enumerate(group):
                if rng.randint(2):pair=pair[::-1]
                truth+='AB'[int(z[pair[1]]>0)]
                for col,i in enumerate(pair):
                    r=records[i];t=sorted(events[r['row']]);name=f'{n+1}{("AB" if stage=="learn" else "XY")[col]}'
                    item=dict(id=name,intervals_ms=r['ici_ms'],level_db=round(r['level'],1))
                    if stage=='learn':item['activation']=round(float(z[i]),4)
                    entries.append(item)
                    with sf.SoundFile('assets/mapping/source/CETI22-027.WAV') as audio:
                        rate=audio.samplerate
                        start=round((t[0]-.05)*rate);audio.seek(start)
                        y=audio.read(round((t[-1]+.05)*rate)-start,always_2d=True).mean(1)
                    hz,x,power=spectrogram(y,rate,nperseg=256,noverlap=128,scaling='spectrum')
                    ax=axes[n,col];mask=hz<=20000
                    ax.pcolormesh(x-.05,hz[mask]/1000,10*np.log10(power[mask]+1e-16),vmin=-95,vmax=-40,shading='auto',rasterized=True)
                    span=t[-1]-t[0]
                    for boundary in (slot,slot+1):ax.axvline(boundary*span/6,color='white',ls=':',lw=.7)
                    ax.set_title(name,fontsize=9);ax.tick_params(labelsize=7)
            fig.supxlabel('Seconds from first marked click');fig.supylabel('Frequency (kHz)')
            fig.tight_layout();fig.savefig(OUT/f'{seed}-{stage}.png',dpi=105);plt.close(fig)
            (OUT/f'{seed}-{stage}.json').write_text(json.dumps(entries))
            if stage=='blind':keys[seed]=truth
    (OUT/'answers.json').write_text(json.dumps(keys))


def ask(model,prompt,panel,path,key):
    if path.exists() and not json.loads(path.read_text()).get('content'):
        path.rename(path.with_name(path.stem+'-empty.json'))
    if not path.exists():
        content=[dict(type='text',text=prompt)]
        if panel:
            url='data:image/png;base64,'+base64.b64encode(panel.read_bytes()).decode()
            content.append(dict(type='image_url',image_url={'url':url}))
        body=dict(model=MODELS[model],max_tokens=2200,reasoning={'effort':'low'},messages=[dict(role='user',content=content)])
        used=sum(float(json.loads(f.read_text())['usage']['cost']) for f in OUT.glob('response-*.json'))
        if used+.055>.4:raise RuntimeError('Smoke test budget reached')
        req=Request('https://openrouter.ai/api/v1/chat/completions',data=json.dumps(body).encode(),
                    headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        with urlopen(req,timeout=150,context=ssl.create_default_context(cafile='/etc/pki/tls/certs/ca-bundle.crt')) as stream:
            response=json.load(stream)
        path.write_text(json.dumps(dict(model=response['model'],content=response['choices'][0]['message']['content'],
                                       usage=response['usage'],prompt=prompt,image=panel.name if panel else None),indent=2))
    return json.loads(path.read_text())['content']


def run():
    from concurrent.futures import ThreadPoolExecutor
    key=next(v.strip().strip('"').strip("'") for k,sep,v in
             (l.strip().removeprefix('export ').partition('=') for l in Path('.env').read_text().splitlines())
             if k.strip()=='OPENROUTER_API' and sep)
    def experiment(spec):
        model,mode,seed,feature,slot=spec
        def call(stage,instruction):
            panel=OUT/f'{seed}-{stage}.png' if mode=='image' else None
            prompt=(f'Five-click sperm-whale codas. The feature activation is averaged in bin {slot+1} of 6 '
                    'equal time bins from first to last marked click. Each row pairs two different codas. '
                    +('Spectrogram panels have fixed color scale and dotted lines mark the bin. ' if panel else '')+
                    instruction+' '+(OUT/f'{seed}-{stage}.json').read_text())
            return ask(model,prompt,panel,OUT/f'response-{model}-{mode}-{seed}-{stage}{"-xy" if stage=="blind" else ""}.json',key)
        desc=call('learn','Using the labeled examples, write one short listener-testable rule for the higher activation. '
                  'If unsupported start with ABSTAIN and say why. Avoid claims about meaning.')
        pred=call('blind','Apply ONLY this frozen description: '+desc+' . Discovery IDs A/B refer only to old examples. X and Y are entirely new codas. Choose which new coda activated in each row. '
                  'Return ONLY four X/Y letters in row order. Guess if uncertain; abstention is tracked separately.')
        import re
        m=re.search(r'(?m)^\s*[`*]*([XY](?:[\s,]*[XY]){3})[`*]*\s*$',pred.strip().upper())
        choice=re.sub('[^XY]','',m.group(1)).translate(str.maketrans('XY','AB')) if m else ''
        truth=json.loads((OUT/'answers.json').read_text())[seed]
        return dict(model=model,condition=mode,seed=seed,feature=feature,description=desc,
                    choices=choice,correct=sum(x==y for x,y in zip(choice,truth)) if m else None,total=4)
    specs=[(m,c,*f) for m in MODELS for c in ('text','image') for f in FEATURES]
    with ThreadPoolExecutor(2) as pool:rows=list(pool.map(experiment,specs))
    (OUT/'results.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    if p.parse_args().stage=='prepare':prepare()
    else:run()
