"""Screen frozen SAE features against coarse acoustic proxies on validation clips."""
import json
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

PROXIES = ('level_db', 'crest_db', 'high_band_fraction')


def descriptors(path, frames):
    audio, rate = sf.read(str(path), always_2d=True)
    y = audio.mean(axis=1)
    # Fractional clip time approximates codec frame alignment (including padding).
    windows = np.array_split(y, frames)
    rms = np.array([np.sqrt((w*w).mean()) for w in windows])
    peak = np.array([np.abs(w).max() for w in windows])
    high = []
    for w in windows:
        power = abs(np.fft.rfft(w * np.hanning(len(w))))**2
        hz = np.fft.rfftfreq(len(w), 1/rate)
        high.append(power[(hz >= 8000) & (hz <= 16000)].sum() /
                    max(power[hz <= 20000].sum(), 1e-20))
    return np.column_stack([20*np.log10(rms+1e-9),
                            20*np.log10((peak+1e-9)/(rms+1e-9)), high])


def normalize(x):
    centered = x - x.mean(axis=0)
    return centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-12)


def main(run, dest):
    config = json.loads((run/'config.json').read_text())
    with (run/config['manifest']).open() as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'validation']
    clips = sorted({r['audio_path'] for r in rows})
    np.random.RandomState(19).shuffle(clips)
    records = []
    for view in config['views']:
        seed = view['seed']
        with np.load(run/view['file']) as data:
            lookup = {s:i for i,s in enumerate(data['sample_id'])}
            codes = data['codes']
        corrs, shifted, examples = [], [], []
        for clip in clips:
            group = sorted((r for r in rows if r['audio_path']==clip),
                           key=lambda r:int(r['sample_id'].rsplit('/',1)[1]))
            z = codes[[lookup[r['sample_id']] for r in group]]
            proxy = normalize(descriptors(Path(clip), len(z)))
            features = normalize(z)
            corrs.append(features.T @ proxy)
            shifted.append(features.T @ np.roll(proxy, len(z)//2, axis=0))
            examples.append(z.argmax(axis=0))
        half = len(clips)//2
        discovery = np.mean(corrs[:half], axis=0)
        for j, name in enumerate(PROXIES):
            feature = int(discovery[:,j].argmax())
            observed = np.array(corrs)[half:,feature,j]
            control = np.array(shifted)[half:,feature,j]
            idx = half + int(observed.argmax())
            records.append([seed,feature,name,discovery[feature,j],observed.mean(),
                            control.mean(),sum(observed>0),len(observed),
                            Path(clips[idx]).name,examples[idx][feature]])
    with dest.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','feature_zero_based','proxy','discovery_mean_r','replication_mean_r',
                         'half_clip_shift_mean_r','positive_clips','replication_clips','example_clip','peak_frame'])
        writer.writerows(records)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    main(args.run,args.dest)
