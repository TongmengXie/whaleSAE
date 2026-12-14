"""Cache unpooled coarse-layer activations for the verified DSWP smoke clip."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from audiotools import AudioSignal
from vampnet.interface import Interface


def checksum(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for name, expected in [
        ("coarse.pth", "0c1194ac517cd969aee295a362f60761"),
        ("codec.pth", "478875644e1591ea771903c18e8b71c7"),
    ]:
        if checksum(args.models / name, "md5") != expected:
            raise ValueError("Checkpoint checksum mismatch: " + name)
    clip = Path(__file__).resolve().parent / "assets" / "1.wav"
    clip_sha = checksum(clip, "sha256")
    if clip_sha != "8d2ff688c55f4fa77ac4ecde320b71dbdc8d409db899bbcf80ed235ecc009057":
        raise ValueError("Audio checksum mismatch")
    torch.set_num_threads(2)
    interface = Interface(codec_ckpt=args.models / "codec.pth",
                          coarse_ckpt=args.models / "coarse.pth", device="cpu").eval()
    with torch.inference_mode():
        signal = AudioSignal(str(clip))
        codes = interface.encode(signal)[:, :interface.coarse.n_codebooks, :]
        inputs = interface.coarse.embedding.from_codes(codes, interface.codec)
        _, layers = interface.coarse(inputs, return_activations=True)
        features = layers[10][0].cpu().numpy()
    if features.ndim != 2 or features.shape[0] != codes.shape[-1] or not np.isfinite(features).all():
        raise ValueError("Invalid token activations")
    np.savez(args.output, H=features, clip_id="orrp/DSWP/1.wav", clip_sha256=clip_sha,
             sample_id=["1.wav/frame/%d" % i for i in range(len(features))],
             hook="coarse.return_activations[10]", codec_sample_rate=interface.codec.sample_rate)
    print(features.shape, features.dtype, "codec rate", interface.codec.sample_rate)


if __name__ == "__main__":
    main()
