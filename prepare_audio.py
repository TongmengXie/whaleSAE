"""Select the predeclared 50-clip DSWP inspection sample without model outputs."""
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent / 'assets'
REV = 'a2e5d6dd02fc60343e1288c33314e14e8b7aa5be'


def main():
    info = json.loads((ROOT / 'dswp.json').read_text())
    if info['sha'] != REV:
        raise ValueError('Unexpected dataset revision')
    names = sorted(f['rfilename'] for f in info['siblings'] if f['rfilename'].endswith('.wav'))
    directory = ROOT / 'inspection'
    directory.mkdir(exist_ok=True)
    rows = []
    for name in sorted(random.Random(19).sample(names, 50)):
        with tempfile.NamedTemporaryFile(dir=directory) as tmp:
            url = 'https://huggingface.co/datasets/orrp/DSWP/resolve/{}/{}'.format(REV, name)
            subprocess.run(['curl', '-fsSL', '--retry', '2', url, '-o', tmp.name], check=True)
            data = Path(tmp.name).read_bytes()
        if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
            raise ValueError(name)
        (directory / name).write_bytes(data)
        rows.append([name, hashlib.sha256(data).hexdigest()] + [''] * 7)
    with (directory / 'annotation.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['clip_id', 'sha256', 'boundaries_s', 'click_times_s', 'count',
                         'overlap_echo', 'confidence', 'annotator', 'exclusion_reason'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
