"""Thin wrapper around the official Development scorer (data/.../development/metric.py, read-only)."""
import importlib.util
import json
from pathlib import Path

import pandas as pd

from .dataset import DATASETS

DEV = DATASETS['02'] / 'development'


def _metric():
    spec = importlib.util.spec_from_file_location('official_metric', DEV / 'metric.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def evaluate_dev(submission_csv):
    """Return a compact dict: score, per-class HOTA/DetA/AssA/LocA, TP/FP/FN/IDSW, alpha curves."""
    m = _metric()
    sol = pd.read_csv(DEV / 'development_solution.csv', dtype=str, keep_default_na=False)
    sub = pd.read_csv(submission_csv, dtype=str, keep_default_na=False)
    sub = sub[sub['Id'].isin(set(sol['Id']))]
    r = m.score_records(sol, sub)
    t = next(iter(r['tracks'].values()))
    out = dict(score=t['score'], DetA=t['DetA'], AssA=t['AssA'], LocA=t['LocA'], IDF1=t['IDF1'],
               TP=t['TP'], FP=t['FP'], FN=t['FN'], IDSW=t['IDSW'], score_source='official metric.py (local Dev M02)')
    out['classes'] = {c: {k: v[k] for k in ('HOTA', 'DetA', 'AssA', 'LocA', 'IDF1', 'TP', 'FP', 'FN', 'IDSW',
                                             'hota_curve', 'HOTA_TP', 'HOTA_FP', 'HOTA_FN')}
                      for c, v in t['classes'].items()}
    return out


if __name__ == '__main__':
    import sys
    print(json.dumps(evaluate_dev(sys.argv[1]), indent=1)[:2000])
