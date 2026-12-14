"""Discovery-only feature selection; Haiku sees one source, prediction is scored locally."""
import argparse
import ast
import csv
import json
import operator
import os
import ssl
from pathlib import Path
from urllib.request import Request,urlopen

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def rule_value(node, values):
    if isinstance(node,ast.Name) and node.id in values: return values[node.id]
    if isinstance(node,ast.Constant) and type(node.value) in (int,float): return node.value
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub): return -rule_value(node.operand,values)
    if isinstance(node,ast.BinOp):
        fn={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}[type(node.op)]
        return fn(rule_value(node.left,values),rule_value(node.right,values))
    if isinstance(node,ast.Compare) and len(node.ops)==1:
        fn={ast.Gt:operator.gt,ast.Lt:operator.lt,ast.GtE:operator.ge,ast.LtE:operator.le}[type(node.ops[0])]
        return int(fn(rule_value(node.left,values),rule_value(node.comparators[0],values)))
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
        fn={'min':min,'max':max,'abs':abs}[node.func.id]
        return fn(*[rule_value(v,values) for v in node.args])
    raise ValueError('Unsupported expression')


def corr(a,b):
    return float(spearmanr(a,b)[0]) if np.ptp(a) and np.ptp(b) else None


def explain(path,prompt):
    if not path.exists():
        key=next(v.strip().strip('"').strip("'") for k,sep,v in
                 (line.strip().removeprefix('export ').partition('=') for line in Path('.env').read_text().splitlines())
                 if k.strip()=='OPENROUTER_API' and sep)
        req=Request('https://openrouter.ai/api/v1/chat/completions',data=json.dumps(dict(
            model='anthropic/claude-haiku-5.5',max_tokens=2400,
            messages=[dict(role='user',content=prompt)])).encode(),
            headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        with urlopen(req,timeout=180,context=ssl.create_default_context(cafile='/etc/pki/tls/certs/ca-bundle.crt')) as response:
            body=json.load(response)
        path.write_text(json.dumps(dict(model=body['model'],usage=body.get('usage'),
                                       content=body['choices'][0]['message']['content'],prompt=prompt),indent=2))
    return json.loads(path.read_text())


def main(root):
    rows=json.loads((root/'codas.json').read_text())
    cache=np.load(root/'binned.npz')
    groups=np.array([r['recording'] for r in rows])
    y=np.array([r['label'] for r in rows])
    tr=groups=='CETI22-027'
    attrs=[dict(zip(['a','b','c','d'],r['ici_ms']),level=round(r['level'],2)) for r in rows]
    output=[]
    for s in ('17','29','43'):
        x=cache[s]
        flat=x[tr].reshape(tr.sum(),-1).astype(float)
        support=(flat>0).sum(0)
        flat-=flat.mean(0)
        score=(y[tr]-y[tr].mean()) @ flat / np.maximum(np.linalg.norm(flat,axis=0),1e-12)
        score[support<8]=0
        chosen=int(abs(score).argmax())
        bin_i,feat=divmod(chosen,x.shape[-1])
        direction=np.sign(score[chosen])
        z=x[:,bin_i,feat]
        rng=np.random.RandomState(19)
        # Shuffle equal activation ranks first; sample across the discovery distribution.
        order=rng.permutation(np.flatnonzero(tr));order=order[np.argsort(z[order],kind='stable')]
        ids=order[np.linspace(0,len(order)-1,20,dtype=int)];rng.shuffle(ids)
        examples=[dict(**attrs[i],activation=round(float(z[i]),4)) for i in ids]
        prompt=('You are interpreting a frozen acoustic-model feature in five-click sperm whale codas. '
                'The four successive click gaps a,b,c,d are in ms; level is whole-coda RMS dB. Activation is averaged over '
                f'the {bin_i+1}th of six equal time bins across the coda. Infer a concise listener-testable hypothesis. '
                'Abstain if unsupported. Give a numeric expression predicting relative activation, larger = stronger. '
                'Use only a,b,c,d,level, numeric constants,+,-,*,/, abs,min,max, comparisons and parentheses. '
                'No unsupported semantic claims. Respond in JSON only: description, expression (string), abstain (boolean). '
                'Examples: '+json.dumps(examples))
        record=explain(root/f'haiku-{s}.json',prompt)
        raw=record['content'].strip()
        if '\\n' in raw and '\n' not in raw:
            raw=raw.replace('\\n','\n')
        start=raw.find('{')
        try:
            desc=json.JSONDecoder().raw_decode(raw[start:])[0]
        except ValueError:
            desc={'abstain':True,'description':'Unparseable response; see original','expression':''}
        pred=None
        if not desc['abstain']:
            try:
                expr=ast.parse(desc['expression'],mode='eval').body
                pred=np.array([rule_value(expr,a) for a in attrs],float)
                if not np.isfinite(pred).all():pred=None
            except (ValueError,KeyError,TypeError,ZeroDivisionError,SyntaxError):
                pass
        swapped=None
        if pred is not None:
            modified=[dict(a, a=a['b'], b=a['a']) for a in attrs]
            swapped=np.array([rule_value(expr,a) for a in modified])
        for g in sorted(set(groups[~tr])):
            mask=(groups==g)
            auc=roc_auc_score(y[mask],direction*z[mask]) if len(set(y[mask]))==2 else None
            output.append(dict(seed=s,feature=feat,time_bin=bin_i+1,recording=g,codas=int(mask.sum()),
                               feature_label_auc=auc,description=desc['description'],expression=desc['expression'],
                               explainer_rho=corr(z[mask],pred[mask]) if pred is not None and not desc['abstain'] else None,
                               swap_changes_score=float(np.mean(pred[mask]!=swapped[mask])) if swapped is not None else None,
                               abstain=desc['abstain']))
    with (root/'explainer.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(output[0]));w.writeheader();w.writerows(output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
