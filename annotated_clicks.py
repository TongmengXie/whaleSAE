"""Test frozen loudness-linked SAE features on externally supplied click times."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

TILE_SECONDS = 2
CALIPER_DB = 3.0
GUARD_FRAMES = 2


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, columns, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def paired_frames(levels, positives, forbidden, caliper=CALIPER_DB):
    """Greedy chronological matching without replacement on the same tile."""
    available = set(range(len(levels))) - set(forbidden)
    pairs = []
    for pos in sorted(set(positives)):
        if not available:
            break
        control = min(available, key=lambda k: (abs(levels[k] - levels[pos]), k))
        if abs(levels[control] - levels[pos]) <= caliper:
            pairs.append((pos, control))
            available.remove(control)
    return pairs


def read_features(run, baseline):
    from wham_smoke import checksum
    config = json.loads((run/'config.json').read_text())
    if config['model'] != 'Project-CETI/wham' or config['hook'] != 'coarse.return_activations[10]':
        raise ValueError('Expected a frozen WhAM coarse layer 10 run')
    rows = read_csv(baseline)
    raw_indices = {int(r['feature']) for r in rows if r['method'] == 'raw_coordinate'}
    if len(raw_indices) != 1:
        raise ValueError('Expected one discovery-selected raw coordinate')
    features = {}
    for view in config['views']:
        seed = int(view['seed'])
        indices = {int(r['feature']) for r in rows if r['method']=='SAE' and int(r['seed'])==seed}
        if len(indices) != 1:
            raise ValueError('Expected one discovery-selected feature for seed %d' % seed)
        path = run/('seed%d.pt' % seed)
        ckpt = torch.load(path, weights_only=True, map_location='cpu')
        # Older best checkpoints omit k. The original pilot uses 32.
        if 'k' not in ckpt and 'topk32' not in config['sae_config'].lower():
            raise ValueError('Checkpoint omits k and the run is not the known TopK32 pilot')
        features[seed] = dict(model=ckpt['model'], scale=ckpt['scale'], k=ckpt.get('k',32),
                              feature=indices.pop(), checkpoint_sha256=checksum(path,'sha256'))
    return raw_indices.pop(), features


def encode(net, samples, rate):
    from audiotools import AudioSignal
    sig = AudioSignal(torch.from_numpy(samples.T.copy()).unsqueeze(0), sample_rate=rate)
    codes = net.encode(sig)[:, :net.coarse.n_codebooks]
    embedded = net.coarse.embedding.from_codes(codes, net.codec)
    _, layers = net.coarse(embedded, return_activations=True)
    return layers[10, 0]


def selected_readouts(frames, raw_index, features):
    results = {'raw_wham': frames[:, raw_index].numpy()}
    for seed, f in features.items():
        model = f['model']
        scores = F.linear(frames / f['scale'] - model['bias'],
                          model['encoder.weight'], model['encoder.bias']).relu()
        values, indices = scores.topk(f['k'])
        results['sae_%d' % seed] = (values * (indices == f['feature'])).sum(dim=1).numpy()
    return results


def frame_levels(samples, rate, dt):
    """Raw mono RMS over nominal codec bins, retaining only complete bins."""
    n = int(len(samples) / (rate * dt))
    edges = np.rint(np.arange(n + 1) * rate * dt).astype(int)
    mono = samples.mean(axis=1, dtype=np.float64)
    sums = np.insert(np.cumsum(mono**2),0,0)
    power = np.diff(sums[edges]) / np.diff(edges)
    return 10 * np.log10(np.maximum(power,1e-18))


def auc_pair(margin):
    return np.mean((margin > 0) + 0.5 * (margin == 0))


@torch.inference_mode()
def evaluate(run, bundle, models, baseline, out, split='external'):
    """Write results into a new directory. No model fitting on annotated audio."""
    from vampnet.interface import Interface
    from wham_smoke import checksum
    recordings = read_csv(bundle/'recordings.csv')
    selected = [r for r in recordings if r['split']==split]
    if not selected:
        raise ValueError('No recordings in split ' + split)
    if len({r['recording_id'] for r in selected}) != len(selected):
        raise ValueError('Duplicate recording ID')
    for r in selected:
        if not r['label_source'].strip() or r['review_status'] not in {'human_reviewed','published_reference'}:
            raise ValueError('External evaluation needs sourced click annotations')
    times = defaultdict(list)
    for row in read_csv(bundle/'clicks.csv'):
        if row['split']==split:
            times[row['recording_id']].append(float(row['click_time_s']))
    if not set(times) <= {r['recording_id'] for r in selected}:
        raise ValueError('Click annotation refers to an unknown recording')
    if out.exists():
        raise FileExistsError(out)
    for name, digest in [('coarse','0c1194ac517cd969aee295a362f60761'),('codec','478875644e1591ea771903c18e8b71c7')]:
        if checksum(models/(name+'.pth'),'md5') != digest:
            raise ValueError('WhAM weight checksum mismatch: '+name)
    raw, features = read_features(run, baseline)
    names = ['level_db','raw_wham'] + ['sae_%d'%s for s in features]
    results, coverage, consistency = [], [], []
    pilot_manifest = run/json.loads((run/'config.json').read_text())['manifest']
    pilot_hashes = {checksum(Path(path),'sha256') for path in {r['audio_path'] for r in read_csv(pilot_manifest)}}
    net = Interface(coarse_ckpt=models/'coarse.pth', codec_ckpt=models/'codec.pth', device='cpu').eval()
    dt = float(net.codec.hop_length) / net.codec.sample_rate
    group_margins = defaultdict(lambda: defaultdict(list))
    for r in selected:
        rid = r['recording_id']
        path = Path(r['audio_path'])
        if checksum(path,'sha256') != r['audio_sha256'] or r['audio_sha256'] in pilot_hashes:
            raise ValueError('Invalid or pilot-identical waveform: '+rid)
        annotations = np.array(sorted(times[rid]), dtype=float)
        unique_frames, short, tail = 0, 0, 0
        matched = []
        with sf.SoundFile(str(path)) as audio:
            rate = audio.samplerate
            if not np.isfinite(annotations).all() or np.any(annotations < 0) or np.any(annotations >= len(audio)/rate):
                raise ValueError('Out-of-range click timestamp: '+rid)
            tile_samples = TILE_SECONDS * rate
            for tile in np.unique(np.floor(annotations/TILE_SECONDS).astype(int)):
                sample_start = int(tile*tile_samples)
                start = sample_start/rate
                audio.seek(sample_start)
                samples = audio.read(tile_samples, dtype='float32',always_2d=True)
                events = annotations[(annotations>=start) & (annotations<start+TILE_SECONDS)]
                if len(samples) < rate/2:
                    short += len(events)
                    continue
                if not np.isfinite(samples).all():
                    raise ValueError('Nonfinite waveform: '+rid)
                levels = frame_levels(samples,rate,dt)
                bins = np.floor((events-start)/dt).astype(int)
                tail += (bins>=len(levels)).sum()
                pos = np.unique(bins[bins<len(levels)])
                unique_frames += len(pos)
                neighborhood = annotations[(annotations>=start-(GUARD_FRAMES+1)*dt) &
                                           (annotations<start+TILE_SECONDS+(GUARD_FRAMES+1)*dt)]
                occupied = np.floor((neighborhood-start)/dt).astype(int)
                forbidden = {int(i+j) for i in occupied for j in range(-GUARD_FRAMES,GUARD_FRAMES+1)}
                pairs = paired_frames(levels,pos,forbidden)
                if not pairs:
                    continue
                frames = encode(net,samples,rate)
                if len(frames)<len(levels) or len(frames)>len(levels)+1 or not frames.isfinite().all():
                    raise ValueError('Clock or finite-value check failed: '+rid)
                scores = dict(level_db=levels, **selected_readouts(frames,raw,features))
                for p,c in pairs:
                    obs = dict(recording_id=rid, split_group=r['split_group'], label_source=r['label_source'],
                               review_status=r['review_status'],tile_start_s=start,
                               positive_frame=int(p),control_frame=int(c))
                    for name in names:
                        obs[name+'_positive'] = float(scores[name][p])
                        obs[name+'_control'] = float(scores[name][c])
                        margin = obs[name+'_positive'] - obs[name+'_control']
                        group_margins[r['split_group']][name].append(margin)
                    matched.append(obs)
        coverage.append(dict(recording_id=rid,split_group=r['split_group'],label_source=r['label_source'],
                             review_status=r['review_status'],source_click_rows=len(annotations),
                             clicks_in_short_tiles=short,clicks_in_partial_frames=int(tail),
                             eligible_unique_click_frames=unique_frames,matched_pairs=len(matched)))
        results.extend(matched)
        for a,b in combinations(features,2):
            da = features[a]['model']['decoder'][features[a]['feature']]
            db = features[b]['model']['decoder'][features[b]['feature']]
            margins = [[o['sae_%d_positive'%s]-o['sae_%d_control'%s] for o in matched] for s in (a,b)]
            variable = len(matched)>1 and all(np.ptp(v)>0 for v in margins)
            consistency.append(dict(recording_id=rid,seed_a=a,feature_a=features[a]['feature'],
                                    seed_b=b,feature_b=features[b]['feature'],
                                    decoder_cosine=F.cosine_similarity(da,db,dim=0).item(),
                                    matched_margin_r=float(np.corrcoef(*margins)[0,1]) if variable else None))
    summary = []
    for name in names:
        values = [auc_pair(np.array(group[name])) for group in group_margins.values()]
        summary.append(dict(method=name,independent_groups=len(values),matched_pairs=len(results),
                            mean_group_paired_concordance=float(np.mean(values)) if values else None))
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/'report'
        dest.mkdir()
        header = ['recording_id','split_group','label_source','review_status','tile_start_s','positive_frame','control_frame']
        write_csv(dest/'pairs.csv',header+[n+'_'+side for n in names for side in ('positive','control')],results)
        for filename,records in [('coverage',coverage),('scores',summary),('seed_consistency',consistency)]:
            write_csv(dest/(filename+'.csv'),list(records[0]),records)
        report = dict(split=split,codec_rate=int(net.codec.sample_rate),hop_samples=int(net.codec.hop_length),
                      tile_seconds=TILE_SECONDS,guard_frames=GUARD_FRAMES,max_loudness_gap_db=CALIPER_DB,
                      raw_coordinate=raw,features={s:{k:f[k] for k in ('checkpoint_sha256','feature','k')} for s,f in features.items()},
                      run=str(run.resolve()),selection_sha256=checksum(baseline,'sha256'),
                      recording_manifest_sha256=checksum(bundle/'recordings.csv','sha256'),
                      click_manifest_sha256=checksum(bundle/'clicks.csv','sha256'))
        (dest/'protocol.json').write_text(json.dumps(report,indent=2))
        dest.rename(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','bundle','models','baseline','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--split',choices=('external','validation'),default='external')
    args = p.parse_args()
    torch.set_num_threads(2)
    evaluate(args.run,args.bundle,args.models,args.baseline,args.out,args.split)
