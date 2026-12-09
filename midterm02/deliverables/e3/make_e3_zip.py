#!/usr/bin/env python3
"""Build the E3 package 112611054_vslam.zip (read-only on the repo and on runs).

  ~/miniforge3/bin/python deliverables/e3/make_e3_zip.py [/home/ee904-pro6000/rickysdc/asset/112611054_vslam.zip]

Layout: README.md, vslam_report_112611054.pdf, result_1.csv, result_2.csv, MANIFEST.json at the root; only the code
used to produce the two results goes under midterm02/ (the containers mount its parent as /workspace and work in
/workspace/midterm02, so the name matters). CODE lists the import closure of the entry scripts (run_slam.py,
run_droid.py, opposite_pgo.py, droid_ba.py) plus the files they call; docs, tests, report sources, unused
experiments are left out. provenance/<run>/ keeps, for each of the 7 scored runs, the same subset of its frozen
source/ snapshot (import closure of that run's entry script, traced inside the snapshot) plus its build files,
test_info.json and source_manifest.json.
"""
import ast
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else '/home/ee904-pro6000/rickysdc/asset/112611054_vslam.zip')
RESULTS = {'result_1.csv': ('track01_full_2611161954',
                            '450f0d338c2d30931e36b8d92d467fdcec7921cbf5f8fbc3c26b3abbd9a2d24b'),
           'result_2.csv': ('track02_full_2611190611',
                            '7011b7043a72ea93726c9433f9b19fbcbee6aa690588aba1c9b7cb4befdf43d9')}
CODE = (['vslam/run_slam.py'] + ['vslam/gslam/%s.py' % m for m in (
            '__init__', 'aperture', 'bundle', 'dataset', 'gpu_cloud', 'gpu_registration', 'imu', 'learned_tracks',
            'outputs', 'params', 'pipeline', 'preprocess', 'scale', 'se3', 'visual', 'viz_stream')]
        + ['scripts/%s' % f for f in (
            'dev.sh', 'create_run.py', 'check_submission.py', 'analyze_external_run.py', 'lap_consistency.py',
            'run_droid.py', 'droid_loops.py', 'opposite_pgo.py', 'road_along.py', 'droid_ba.py')]
        + ['docker/droid/Dockerfile', 'docker/droid/run.sh',
           'Dockerfile', 'docker-compose.yml', 'requirements.txt', 'requirements-learned.txt'])
# Scored runs and the entry script each one ran (the tool scripts are called by every entry).
CHAIN = {'track01_full_2611161931': 'vslam/run_slam.py', 'track01_full_2611161954': 'scripts/run_droid.py',
         'track02_full_2611171739': 'vslam/run_slam.py', 'track02_full_2611172248': 'vslam/run_slam.py',
         'track02_full_2611172006': 'scripts/run_droid.py', 'track02_full_2611172340': 'scripts/opposite_pgo.py',
         'track02_full_2611190611': 'scripts/droid_ba.py'}
TOOLS = ['scripts/create_run.py', 'scripts/check_submission.py', 'scripts/analyze_external_run.py']
BUILD = ['Dockerfile', 'docker-compose.yml', 'requirements.txt', 'requirements-learned.txt', 'docker/droid/Dockerfile',
         'docker/droid/run.sh']
DROID_SHA = '46476ef64cde45a97504910d6f3de2eef7b398ec1c6e4e668815c29076024526'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()



def closure(root, starts):
    """Local .py files reachable by import (at any nesting level) from starts, inside root/{vslam,scripts}."""
    def found(base, parts):
        c = base.joinpath(*parts)
        return [f for f in (c.with_suffix('.py'), c / '__init__.py') if f.exists()]
    seen, todo = set(), [root / f for f in starts if (root / f).exists()]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for n in ast.walk(ast.parse(f.read_text(encoding='utf-8'))):
            if isinstance(n, ast.Import):
                mods = [a.name.split('.') for a in n.names]
            elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
                mods = [n.module.split('.')] + [n.module.split('.') + [a.name] for a in n.names]
            elif isinstance(n, ast.ImportFrom):   # relative import inside a package
                base = f.parent
                for _ in range(n.level - 1):
                    base = base.parent
                head = n.module.split('.') if n.module else []
                todo += found(base, head) + [g for a in n.names for g in found(base, head + [a.name])]
                todo += found(base, [])
                continue
            else:
                continue
            for parts in mods:
                for base in (root / 'vslam', root / 'scripts'):
                    todo += found(base, parts) + [g for i in range(1, len(parts)) for g in found(base, parts[:i])]
    return sorted(f.relative_to(root).as_posix() for f in seen)


entries = [('README.md', ROOT / 'deliverables/e3/README.md'),
           ('vslam_report_112611054.pdf', ROOT / 'deliverables/vslam_report_112611054.pdf')]
for name, (run, want) in RESULTS.items():
    src = ROOT / 'outputs/run' / run / name
    assert sha(src) == want, 'SHA mismatch: %s' % src
    entries.append((name, src))
entries += [('midterm02/' + f, ROOT / f) for f in CODE]
w = ROOT / 'outputs/cache/droid/droid.pth'
assert sha(w) == DROID_SHA
entries.append(('midterm02/outputs/cache/droid/droid.pth', w))
for run, entry in CHAIN.items():
    r = ROOT / 'outputs/run' / run
    entries += [('midterm02/provenance/%s/%s' % (run, f), r / f) for f in ('test_info.json', 'source_manifest.json')]
    used = closure(r / 'source', [entry] + TOOLS) + [f for f in BUILD if (r / 'source' / f).exists()]
    entries += [('midterm02/provenance/%s/source/%s' % (run, f), r / 'source' / f) for f in used]

names = [a for a, _ in entries]
assert len(names) == len(set(names)), 'duplicate entries'
manifest = {a: dict(sha256=sha(p), bytes=p.stat().st_size) for a, p in entries}
OUT.parent.mkdir(parents=True, exist_ok=True)
tmp = OUT.with_suffix('.zip.part')
with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for a, p in entries:
        z.write(p, a)
    z.writestr('MANIFEST.json', json.dumps(manifest, indent=1, ensure_ascii=False))
tmp.replace(OUT)
with zipfile.ZipFile(OUT) as z:
    bad = z.testzip()
    assert bad is None, bad
    n = len(z.namelist())
print('wrote', OUT, '%.1f MB' % (OUT.stat().st_size / 1e6), n, 'files')
print('zip sha256', sha(OUT))
