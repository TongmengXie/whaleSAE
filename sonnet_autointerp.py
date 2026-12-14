"""Generate acoustic hypotheses then blind-test them in fresh Sonnet calls."""
import argparse
import base64
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = 'anthropic/claude-sonnet-5.5'
DISCOVERY = """These are 300 ms spectrogram windows around an SAE frame in sperm whale recordings.
Each row compares an active centre (A) with a zero-activation centre (B). Infer one falsifiable
acoustic description useful to a listener. Include an operational prediction rule. Consider
artifacts, abstain if inconsistent, and distinguish acoustic regularity from evidence about
language. Caller and meaning labels are unavailable. Return only JSON with string fields
description, rule, limitation and boolean abstain."""


def complete(key, image, prompt, path):
    if not path.exists():
        data = base64.b64encode(image.read_bytes()).decode()
        parts = [{'type':'text','text':prompt}, {'type':'image_url','image_url':
                 {'url':'data:image/png;base64,' + data}}]
        body = dict(model=MODEL,max_tokens=1800,messages=[dict(role='user',content=parts)])
        req = Request('https://openrouter.ai/api/v1/chat/completions', data=json.dumps(body).encode(),
                      headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        with urlopen(req,timeout=180) as stream:
            response=json.load(stream)
        path.write_text(json.dumps(dict(prompt=prompt,image=image.name, model=response['model'],
            usage=response.get('usage'),id=response['id'],content=response['choices'][0]['message']['content']),indent=2))
    text=json.loads(path.read_text())['content'].strip()
    if text.startswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0]
    return json.loads(text)


def main(folder, out):
    key=os.environ.get('OPENROUTER_API')
    if not key:
        for line in Path('.env').read_text().splitlines():
            name,sep,value=line.strip().removeprefix('export ').partition('=')
            if sep and name.strip()=='OPENROUTER_API':
                key=value.strip().strip('"').strip("'")
    if not key:
        raise SystemExit('OPENROUTER_API missing')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for image in sorted(folder.glob('*-train.png')):
        idx=int(image.name.split('-')[0])
        desc=complete(key,image,DISCOVERY,out/f'{idx}-description.json')
        row=dict(feature=idx,**desc)
        if not desc['abstain']:
            prompt=('Use the following frozen rule to choose the active centre in each numbered A/B row. '
                    'Return only JSON with choices as one string of A/B characters in row order. '+json.dumps(desc))
            prediction=complete(key,folder/f'{idx}-validation.png',prompt,out/f'{idx}-prediction.json')
            row['choices']=prediction['choices']
        rows.append(row)
    answers=json.loads((folder/'key.json').read_text())
    for row in rows:
        if 'choices' in row:
            truth=''.join(r['side'] for r in answers if r['feature']==row['feature'] and r['split']=='validation' and r['active'])
            picks=row['choices']
            if len(picks)!=len(truth) or set(picks)-set('AB'):
                raise ValueError('Invalid predictions')
            row.update(pairs=len(truth),correct=sum(a==b for a,b in zip(picks,truth)))
    (out/'summary.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    main(args.folder,args.out)
