#!/usr/bin/env python3
"""Copy Track01 candidate submissions into outputs/upload/<name>/ for the user to upload (read-only w.r.t. runs).

  python scripts/t1_pack_upload.py t1_batch7 1_6B=track01_full_2612111822 2_7B=track01_full_... [...]

Each file becomes <order_label>.csv (copied byte for byte from <run>/submission_1.csv); SHA256SUMS and a
manifest.json (run, variant, Dev HOTA, row count, validator result) are written next to them.
"""
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from create_run import TZ, digest  # noqa: E402


def main():
    name, items = sys.argv[1], sys.argv[2:]
    out = ROOT / 'outputs/upload' / ('%s_%s' % (name, datetime.now(TZ).strftime('%y%m%d%H%M')))
    out.mkdir(parents=True)
    ds = ROOT / 'data/track01/dataset_track01'
    man, sums = [], []
    for it in items:
        label, run = it.split('=')
        src = ROOT / 'outputs/run' / run / 'submission_1.csv'
        dst = out / ('%s.csv' % label)
        shutil.copyfile(src, dst)
        info = json.loads((ROOT / 'outputs/run' / run / 'test_info.json').read_text())
        v = subprocess.run([sys.executable, '-B', str(ds / 'validate_submission.py'), str(dst), '--frames',
                            str(ds / 'frames.csv'), '--role', 'test'], capture_output=True, text=True)
        sha = digest(dst)
        assert sha == digest(src)
        sums.append('%s  %s' % (sha, dst.name))
        man.append(dict(file=dst.name, run=run, variant=info.get('variant'), note=info.get('note'),
                        dev_hota=info.get('dev_hota', {}).get('score'), rows=info.get('test_stats', {}).get('objects'),
                        sha256=sha, validator_rc=v.returncode, validator=(v.stdout + v.stderr).strip()[-200:]))
        print(dst.name, run, 'validator rc', v.returncode, sha[:16])
    (out / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    (out / 'manifest.json').write_text(json.dumps(man, indent=1))
    print('->', out)


if __name__ == '__main__':
    main()
