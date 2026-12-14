"""One text-only feature description and one blind activation prediction via OpenRouter."""
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
from scipy.stats import spearmanr

root = Path('autointerp/codas-39124168')
out = root/'haiku-smoke'
out.mkdir(exist_ok=True)
model = 'anthropic/claude-haiku-5.5'


def ask(stage, prompt):
    path = out/(stage+'.json')
    if not path.exists():
        key = next(v.strip().strip('"').strip("'") for k,sep,v in
                   (line.strip().removeprefix('export ').partition('=') for line in Path('.env').read_text().splitlines())
                   if sep and k.strip()=='OPENROUTER_API')
        body = dict(model=model, max_tokens=3000, messages=[dict(role='user',content=prompt)])
        req = Request('https://openrouter.ai/api/v1/chat/completions',data=json.dumps(body).encode(),
                      headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        try:
            with urlopen(req,timeout=150) as stream:
                resp=json.load(stream)
        except HTTPError as err:
            raise SystemExit(f'OpenRouter returned HTTP {err.code} during {stage}')
        path.write_text(json.dumps(dict(model=resp['model'],usage=resp.get('usage'),
                                       prompt=prompt,content=resp['choices'][0]['message']['content']),indent=2))
    raw=json.loads(path.read_text())['content'].strip()
    if raw.startswith('```'):
        raw=raw.split('\n',1)[-1].rsplit('```',1)[0]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        if stage != 'description':
            raise
        # Some providers escape a fenced response and truncate its last field.
        # Keep the original answer intact. A missing abstain field stays unknown.
        return dict(verbatim_partial_response=json.loads(path.read_text())['content'],
                    abstain=None, status='incomplete description; exploratory scoring only')


def main():
    codas=json.loads((root/'codas.json').read_text())
    with (root/'features.csv').open() as f:
        pool=[r for r in csv.DictReader(f) if r['seed']=='29' and int(r['discovery_active_codas'])>=20
              and r['discovery_descriptor']=='median_ici_s']
    feature=int(max(pool,key=lambda r:abs(float(r['discovery_rho'])))['feature'])
    z=np.load(root/'coda_readouts.npz')['29'][:,feature]
    train=np.array([i for i,r in enumerate(codas) if r['split']=='discovery'])
    test=np.array([i for i,r in enumerate(codas) if r['split']=='evaluation'])
    selected=train[np.argsort(z[train],kind='stable')[np.linspace(0,len(train)-1,16,dtype=int)]]
    def packet(i):
        r=codas[i]
        return dict(intervals_ms=np.round(np.diff(r['times'])*1000).astype(int).tolist(),level_db=round(r['level_db'],1))
    examples=[dict(**packet(i),activation=round(float(z[i]),4)) for i in selected]
    desc=ask('description','Infer a falsifiable acoustic pattern for one SAE latent from whole sperm-whale codas. '
             'Inputs are successive click intervals and RMS level. Activation is a mean over coda frames. '
             'Examples span activation quantiles. No caller, behavior or semantic labels. Allow abstention. '
             'Return JSON with description, prediction_rule, limitation and boolean abstain. Data: '+json.dumps(examples))
    print('feature',feature,desc,flush=True)
    if desc['abstain']:
        return
    pred=ask('blind','Use this frozen description to predict relative feature activation for each unseen coda. '
             'Return only JSON with scores: one numeric score per input, in order, higher means stronger. '
             +json.dumps(desc)+' Inputs: '+json.dumps([packet(i) for i in test]))
    scores=np.array(pred['scores'],dtype=float)
    if scores.shape!=(len(test),) or not np.isfinite(scores).all(): raise ValueError('Invalid scores')
    def rho(x,y):
        return float(spearmanr(x,y)[0]) if np.ptp(x) and np.ptp(y) else None
    result=dict(seed=29,feature=feature,selection='largest absolute discovery median-ICI correlation among eligible seed-29 features',
                discovery_examples=len(selected),evaluation_codas=len(test),model_rho=rho(scores,z[test]))
    for k in ['median_ici_s','level_db']:
        x=np.array([r[k] for r in codas])
        sign=np.sign(rho(x[train],z[train]) or 0)
        result[k+'_baseline_rho']=rho(sign*x[test],z[test])
    (out/'scores.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    main()
