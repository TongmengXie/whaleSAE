"""Run the frozen 50-clip, k=32 pilot on CPU."""
import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import correlate, correlation_lags, resample_poly
from torch import nn
from torch.nn import functional as F
from audiotools import AudioSignal
from vampnet.interface import Interface
from wham_smoke import checksum

AUDIO = Path(__file__).resolve().parent / 'assets/inspection'
SEEDS = (17, 29, 43)
D, WIDTH, K = 1280, 2560, 32


def grouped_split(excluded):
    signals, groups, seen = {}, {}, {}
    with (AUDIO / 'annotation.csv').open() as f:
        for row in csv.DictReader(f):
            name, digest = row['clip_id'], row['sha256']
            if name in groups or checksum(AUDIO / name, 'sha256') != digest:
                raise ValueError(name)
            if digest in seen:
                excluded[name] = "byte duplicate of " + seen[digest]
                continue
            seen[digest] = name
            y, rate = sf.read(AUDIO / name, always_2d=True)
            gcd = math.gcd(rate, 8000)
            y = resample_poly(y.mean(axis=1), 8000//gcd, rate//gcd)
            y -= y.mean()
            norm = np.linalg.norm(y)
            if norm <= 0:
                excluded[name] = 'zero variance in mono duplicate-screen waveform'
                continue
            signals[name] = y / norm
            groups[name] = name
    for a, b in combinations(signals, 2):
        x, y = signals[a], signals[b]
        lags = correlation_lags(len(x), len(y))
        overlap = np.minimum(len(x), lags + len(y)) - np.maximum(0, lags)
        valid = overlap >= .8 * max(len(x), len(y))
        if valid.any() and np.abs(correlate(x, y, method='fft')[valid]).max() >= .90:
            old, new = groups[b], groups[a]
            groups = {n: new if g == old else g for n, g in groups.items()}
    order = np.random.RandomState(19).permutation(sorted(set(groups.values())))
    train, val, test = np.split(order, [int(.6*len(order)), int(.8*len(order))])
    if min(map(len, (train, val, test))) == 0:
        raise ValueError('Insufficient groups')
    return {n: (g, 'train' if g in train else 'validation' if g in val else 'test')
            for n, g in groups.items()}


class SAE(nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.encoder = nn.Linear(D, WIDTH)
        self.decoder = nn.Parameter(F.normalize(torch.randn(WIDTH, D), dim=1))
        self.bias = nn.Parameter(mean.clone())
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder)
            self.encoder.bias.zero_()

    def forward(self, x):
        v, i = self.encoder(x - self.bias).relu().topk(K, dim=1)
        z = x.new_zeros((len(x), WIDTH)).scatter_(1, i, v)
        return z @ self.decoder + self.bias, z


def train(h, clips, splits, seed, out, epochs=100, patience=20):
    torch.manual_seed(seed)
    train_x = h[splits == 'train']
    mean = train_x.mean(0)
    scale = (train_x - mean).square().mean().sqrt()
    if not scale.isfinite() or scale <= 0:
        raise ValueError('Invalid training scale')
    x = h / scale
    model = SAE(mean / scale)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    rng = torch.Generator().manual_seed(101)
    train_idx = torch.from_numpy(np.flatnonzero(splits == 'train'))
    valid = splits == 'validation'
    best = float('inf')
    ckpt = out / ('seed%d.pt' % seed)
    best_epoch = 0
    history = []
    for epoch in range(epochs):
        for idx in train_idx[torch.randperm(len(train_idx), generator=rng)].split(256):
            pred, _ = model(x[idx])
            loss = F.mse_loss(pred, x[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                model.decoder.copy_(F.normalize(model.decoder, dim=1))
        with torch.no_grad():
            rec, z = model(x[valid])
            errors = ((rec - x[valid]) * scale).square().mean(1)
            names = np.unique(clips[valid])
            score = np.mean([errors[clips[valid] == n].mean().item() for n in names])
            if not np.isfinite(score):
                raise ValueError('Nonfinite validation MSE')
            fired = torch.stack([(z[clips[valid] == n] > 0).any(0) for n in names]).sum(0)
            train_errors = []
            for batch in train_x.split(256):
                train_pred, _ = model(batch / scale)
                train_errors.append((train_pred * scale - batch).square().mean(1))
            train_errors = torch.cat(train_errors)
            train_names = clips[splits == 'train']
            train_score = np.mean([train_errors[train_names == n].mean().item()
                                   for n in np.unique(train_names)])
            history.append(dict(train_clip_mse=train_score, epoch=epoch+1, clip_mse=score, active_per_frame=(z > 0).sum(1).float().mean().item(),
                                unused=int((fired == 0).sum()), recurrent=int((fired >= 2).sum())))
            if score < best:
                best = score
                best_epoch = epoch + 1
                torch.save(dict(model=model.state_dict(), scale=scale, epoch=epoch+1), ckpt)
            stopping = epoch + 1 - best_epoch >= patience
            if stopping or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
                snapshot = out / ('seed%d-epoch%03d.pt' % (seed, epoch + 1))
                temporary = snapshot.with_suffix('.tmp')
                torch.save(dict(model=model.state_dict(), scale=scale, epoch=epoch+1,
                                seed=seed, k=K, validation_clip_mse=float(score)), temporary)
                temporary.replace(snapshot)
            if stopping:
                break
    model.load_state_dict(torch.load(ckpt, weights_only=True)['model'])
    (out / ('history%d.json' % seed)).write_text(json.dumps(history, indent=2))
    with torch.no_grad():
        return torch.cat([model(batch)[1] for batch in x.split(256)]).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('models', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--epochs', type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    excluded = {}
    groups = grouped_split(excluded)
    (out / 'exclusions.json').write_text(json.dumps(excluded, indent=2))
    (out / 'split.json').write_text(json.dumps(groups, indent=2))
    for name, digest in [('coarse', '0c1194ac517cd969aee295a362f60761'), ('codec', '478875644e1591ea771903c18e8b71c7')]:
        if checksum(args.models / (name + '.pth'), 'md5') != digest:
            raise ValueError(name)
    net = Interface(coarse_ckpt=args.models/'coarse.pth', codec_ckpt=args.models/'codec.pth', device='cpu').eval()
    clips, ids, arrays = [], [], []
    with torch.inference_mode():
        for name in sorted(groups):
            codes = net.encode(AudioSignal(str(AUDIO/name)))[:, :net.coarse.n_codebooks]
            _, layers = net.coarse(net.coarse.embedding.from_codes(codes, net.codec), return_activations=True)
            frames = layers[10, 0]
            if frames.shape != (codes.shape[-1], D) or not frames.isfinite().all():
                raise ValueError(name)
            arrays.append(frames.clone())
            clips.extend([name]*len(frames))
            ids.extend('%s/frame/%d' % (name, i) for i in range(len(frames)))
    print('Extracted', len(ids), 'frames from', len(groups), 'clips', flush=True)
    del net
    h = torch.cat(arrays)
    np.savez(out/'activations.npz', H=h.numpy(), sample_id=ids)
    with (out/'manifest.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['sample_id','source_id','recording_session','clip_group','split','label_source','audio_path'])
        for key, name in zip(ids, clips):
            w.writerow([key,'','',*groups[name],'',str(AUDIO/name)])
    splits = np.array([groups[n][1] for n in clips])
    config = dict(model='Project-CETI/wham', revision='00a8b787c040db23cd51ac4417481a09ac354985',
                  hook='coarse.return_activations[10]', preprocessing='Interface.encode native waveform, unpooled',
                  training_overlap='SAEs train groups only; WhAM pretraining overlap unknown',
                  sae_config='1280-2560-1280 ReLU TopK32; see pilot_k32.md', manifest='manifest.csv', views=[])
    val = splits == 'validation'
    mean = h[splits == 'train'].mean(0)
    torch.manual_seed(101)
    _, _, basis = torch.pca_lowrank(h[splits == 'train'] - mean, q=48, center=False, niter=5)
    v = basis[:, :32]
    centered = h[val] - mean
    err = (centered - (centered @ v) @ v.T).square().mean(1)
    names = np.array(clips)[val]
    (out/'pca32.json').write_text(json.dumps({'validation_clip_mse':float(np.mean(
        [err[names == n].mean().item() for n in np.unique(names)]))}))
    for seed in SEEDS:
        z = train(h, np.array(clips), splits, seed, out, epochs=args.epochs)
        path = out/('z%d.npz' % seed)
        np.savez_compressed(path, codes=z, sample_id=ids)
        config['views'].append(dict(file=path.name, shape=list(z.shape), dtype=str(z.dtype),
                                    sha256=checksum(path, 'sha256'), seed=seed))
        print('Finished seed', seed, flush=True)
    (out/'config.json').write_text(json.dumps(config, indent=2))


if __name__ == '__main__':
    main()
