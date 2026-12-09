#!/usr/bin/env python3
"""Copy the SLAM results this project starts from into inputs/trackXX/ and record their SHA256 (standard library only).

Run on the host once (inputs/ is read-only inside the container); gsplat_scene.py refuses to train if a copy is
missing or its SHA no longer matches the manifest.

  python3 scripts/copy_inputs.py            # both tracks
"""
import hashlib
import json
import shutil
from pathlib import Path

GS_ROOT = Path(__file__).resolve().parents[1]      # midterm02/gaussian_splatting
M2 = GS_ROOT.parent                                # midterm02
SOURCES = {   # name in inputs/trackXX/ -> source under midterm02/
    '01': {'poses.csv': 'outputs/run/track01_full_2611161954/result_1.csv',          # D2, Private 0.063 (selected, 1st)
           'pose_run_test_info.json': 'outputs/run/track01_full_2611161954/test_info.json',   # self-calibration
           'metric_ref.csv': 'outputs/run/track01_full_2611161931/result_1.csv'},    # gslam E21 (LoGeR scale)
    '02': {'poses.csv': 'outputs/run/track02_full_2611230042/result_2.csv',          # guided, Private 0.419 (best)
           'pose_run_test_info.json': 'outputs/run/track02_full_2611230042/test_info.json',
           'metric_ref.csv': 'outputs/run/track02_full_2611172248/result_2.csv'},    # gslam E27 (BA input)
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    for track, files in SOURCES.items():
        dst = GS_ROOT / 'inputs' / f'track{track}'
        dst.mkdir(parents=True, exist_ok=True)
        man = {}
        for name, src in files.items():
            shutil.copyfile(M2 / src, dst / name)
            assert sha(dst / name) == sha(M2 / src)
            man[name] = dict(source=f'midterm02/{src}', sha256=sha(dst / name))
        (dst / 'manifest.json').write_text(json.dumps(man, indent=2) + '\n', encoding='utf-8')
        print(track, json.dumps(man, indent=1))


if __name__ == '__main__':
    main()
