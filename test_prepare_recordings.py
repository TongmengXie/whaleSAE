import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from prepare_recordings import EVENT_FIELDS, RECORD_FIELDS, prepare, sha256


def write(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


class RecordingMapping(unittest.TestCase):
    def test_sessions_paths_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ann = root / "source.txt"
            ann.write_text("synthetic click annotations")
            metadata, events = [], []
            for i, session in enumerate(("A", "A", "B", "")):
                wav = root / f"{i}.wav"
                sf.write(wav, np.full(8000, 0.1 * i), 8000)
                metadata.append([str(i), wav.name, ann.name, sha256(wav), sha256(ann),
                                 session, "synthetic", "fixture"])
                events.append([str(i), "", "0.50"])
            a, b = root / "records.csv", root / "input.csv"
            write(a, RECORD_FIELDS, metadata)
            write(b, EVENT_FIELDS, events)
            out = root / "out"
            prepare(a, b, out, mode="grouped")
            with (out / "recordings.csv").open() as f:
                records = list(csv.DictReader(f))
            with (out / "clicks.csv").open() as f:
                clicks = list(csv.DictReader(f))
            self.assertEqual(records[0]["split"], records[1]["split"])
            self.assertEqual({r["split"] for r in records}, {"train", "validation", "test"})
            for r, click in zip(records, clicks):
                self.assertEqual(r["split_group"], click["split_group"])
                self.assertEqual(r["duration_s"], "1.0")
                self.assertTrue(Path(r["audio_path"]).is_absolute())
            events[0][-1] = "1.0"
            write(b, EVENT_FIELDS, events)
            with self.assertRaisesRegex(ValueError, "outside recording"):
                prepare(a, b, root / "invalid")
            self.assertFalse((root / "invalid").exists())
            metadata[0][3] = "0" * 64
            write(a, RECORD_FIELDS, metadata)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare(a, b, root / "invalid")


if __name__ == "__main__":
    unittest.main()
