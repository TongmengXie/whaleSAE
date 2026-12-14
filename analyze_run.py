"""Run the validation-only WhAM analyses on a completed three-seed training run."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import autointerp
import feature_atlas
import loudness_baseline
from wham_poc import evaluate, load


def analyze(run, destination, annotated_bundle=None, wham_models=None, annotated_split="external"):
    if destination.exists():
        raise FileExistsError(destination)
    config = json.loads((run/'config.json').read_text())
    seeds = [v['seed'] for v in config['views']]
    matrices, splits = load(run/'config.json')
    with (run/config['manifest']).open() as stream:
        clips = {r['audio_path'] for r in csv.DictReader(stream) if r['split']=='validation'}
    if len(clips) < 2:
        raise ValueError('Need at least two validation clips')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp)/'report'
        out.mkdir()
        autointerp.main(run,out/'validation.csv')
        feature_atlas.main(run,out)
        loudness_baseline.compare(run,out/'loudness_baseline.csv')
        with (out/'shared_directions.csv').open('w',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['component','source_seed','reference_seed','matching','validation_r2'])
            for component,a,b,control,r2 in evaluate(matrices,splits,'validation',32):
                writer.writerow([component,seeds[a-1],seeds[b-1],control,r2])
        (out/'provenance.json').write_text(json.dumps(dict(run=str(run.resolve()),
            config=config,validation_clips=sorted(clips),split_seed=19),indent=2))
        if annotated_bundle is not None:
            from annotated_clicks import evaluate as evaluate_clicks
            evaluate_clicks(run, annotated_bundle, wham_models, out/'loudness_baseline.csv',
                            out/'annotated_clicks', annotated_split)
        out.rename(destination)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--annotated-bundle',type=Path,help='Normalized recordings.csv and clicks.csv directory')
    p.add_argument('--wham-models',type=Path,help='Directory containing the WhAM codec and coarse weights')
    p.add_argument('--annotated-split',choices=('external','validation'),default='external')
    args=p.parse_args()
    if bool(args.annotated_bundle) != bool(args.wham_models):
        p.error('--annotated-bundle and --wham-models must be supplied together')
    analyze(args.run,args.out or args.run/'analysis',args.annotated_bundle,args.wham_models,args.annotated_split)
