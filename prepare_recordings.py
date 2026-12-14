"""Validate a recording-to-annotation mapping and split recordings before cropping.

Use after a source-specific importer has converted timestamps to seconds from the
start of the exact audio file. Keep its native annotation file and evidence of
the conversion alongside the two input CSVs. Extra provenance columns survive
normalization. An empty coda or session ID means the source did not supply one.
"""
import argparse
import csv
import hashlib
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf


RECORD_FIELDS = (
    "recording_id", "audio_path", "annotation_path", "audio_sha256",
    "annotation_sha256", "session_id", "label_source", "review_status",
)
EVENT_FIELDS = ("recording_id", "coda_id", "click_time_s")
ASSIGNED_FIELDS = ("split_group", "split")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(required).issubset(fields):
            raise ValueError(f"{path} needs unique column names including {required}")
        if set(ASSIGNED_FIELDS).intersection(fields):
            raise ValueError(f"{path} already contains split assignments")
        rows = list(reader)
        if not rows or any(None in row or None in row.values() for row in rows):
            raise ValueError(f"{path} is empty or contains inconsistent CSV rows")
    return rows


def assign_groups(groups, mode, seed):
    groups = sorted(set(groups))
    if mode == "external":
        return dict.fromkeys(groups, "external")
    if mode != "grouped" or len(groups) < 3:
        raise ValueError("Grouped train/validation/test evaluation needs at least three groups")
    random.Random(seed).shuffle(groups)
    n_train = min(len(groups) - 2, max(1, round(0.6 * len(groups))))
    n_validation = min(len(groups) - n_train - 1, max(1, round(0.2 * len(groups))))
    roles = ["train"] * n_train + ["validation"] * n_validation
    roles.extend(["test"] * (len(groups) - len(roles)))
    return dict(zip(groups, roles))


def prepare(recordings_csv, clicks_csv, out, mode="external", seed=19):
    if out.exists():
        raise FileExistsError(out)
    recordings = read_csv(recordings_csv, RECORD_FIELDS)
    by_id = {}
    audio_digests = set()
    verified = {}
    for row in recordings:
        key = row["recording_id"]
        if key in by_id or not all(row[k].strip() for k in RECORD_FIELDS if k != "session_id"):
            raise ValueError(f"Duplicate recording ID or missing provenance for {key!r}")
        for kind in ("audio", "annotation"):
            path = (recordings_csv.parent / row[f"{kind}_path"]).resolve(strict=True)
            if path not in verified:
                verified[path] = sha256(path)
            if verified[path] != row[f"{kind}_sha256"].lower():
                raise ValueError(f"{key}: {kind} SHA-256 mismatch")
            row[f"{kind}_path"] = str(path)
        audio_digest = row["audio_sha256"].lower()
        if audio_digest in audio_digests:
            raise ValueError(f"{key}: repeated audio bytes; consolidate annotations for a single recording")
        audio_digests.add(audio_digest)
        audio = sf.info(row["audio_path"])
        if audio.frames < 1 or audio.samplerate < 1:
            raise ValueError(f"{key}: empty audio")
        row.update(channels=audio.channels, sample_rate_hz=audio.samplerate,
                   duration_s=audio.frames / audio.samplerate)
        row["split_group"] = "session/" + row["session_id"] if row["session_id"] else "recording/" + key
        by_id[key] = row

    assignments = assign_groups((r["split_group"] for r in recordings), mode, seed)
    for row in recordings:
        row["split"] = assignments[row["split_group"]]

    events = read_csv(clicks_csv, EVENT_FIELDS)
    seen = set()
    for event in events:
        key = event["recording_id"]
        if key not in by_id:
            raise ValueError(f"Event references unknown recording {key!r}")
        time = float(event["click_time_s"])
        if not math.isfinite(time) or not 0 <= time < by_id[key]["duration_s"]:
            raise ValueError(f"{key}: click timestamp outside recording: {time}")
        event.setdefault("caller_id", "")
        unique = (key, event["caller_id"], event["coda_id"], time)
        if unique in seen:
            raise ValueError(f"Duplicate click entry {unique}")
        seen.add(unique)
        event.update({k: by_id[key][k] for k in ASSIGNED_FIELDS})
    events.sort(key=lambda row: (row["recording_id"], float(row["click_time_s"])))

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        ready = Path(temp) / "ready"
        ready.mkdir()
        for name, rows in [("recordings", recordings), ("clicks", events)]:
            with (ready / f"{name}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        ready.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings_csv", type=Path)
    parser.add_argument("clicks_csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["external", "grouped"], default="external")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    prepare(args.recordings_csv, args.clicks_csv, args.output, args.mode, args.seed)
