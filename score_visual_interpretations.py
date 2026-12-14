"""Score frozen A/B predictions and summarize nearest-decoder feature agreement."""
import argparse
import csv
import json
from pathlib import Path


def score(directory):
    key=json.loads((directory/'key.json').read_text())
    matches=json.loads((directory/'seed_matches.json').read_text())
    predictions=json.loads((directory/'predictions.json').read_text())
    with (directory/'results.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['feature','hypothesis','choices','correct','total','seed17_feature','seed17_cosine',
                    'seed17_concordance','seed43_feature','seed43_cosine','seed43_concordance'])
        for pred in predictions:
            feature=pred['feature']
            answers={r['pair']:r['side'] for r in key if r['split']=='validation'
                     and r['active'] and r['feature']==feature}
            choices=pred['choices']
            if len(choices)!=len(answers) or any(s not in 'AB' for s in choices):
                raise ValueError('Missing or invalid prediction')
            row=[feature,pred['hypothesis'],choices,sum(s==answers[i] for i,s in enumerate(choices,1)),len(choices)]
            for seed in (17,43):
                pairs=[r for r in matches if r['feature']==feature and r['seed']==seed]
                row.extend([pairs[0]['match'],pairs[0]['cos'],sum(r['concordance'] for r in pairs)/len(pairs)])
            w.writerow(row)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    score(p.parse_args().directory)
