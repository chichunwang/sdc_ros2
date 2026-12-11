"""Development set (M02) access: GT, calibration and scoring with the own HOTA implementation.

The GT is only used for evaluation, never as a prediction input.
"""
import csv
import json
from pathlib import Path

from mot.geometry import scope_from_calibration
from mot.hota import evaluate
from mot.submission import read_submission, sequence_of

ROOT = Path(__file__).resolve().parents[1]
TRACK02_DIR = ROOT / 'data' / 'track02' / 'dataset_track02'
DEV_SOLUTION = TRACK02_DIR / 'development' / 'development_solution.csv'


def load_solution(path=DEV_SOLUTION):
    """Return (frame_ids, gt, calibs).

    gt[seq] = list over frames (ordered by frame) of lists of dict(id, cls, xyz, status);
    calibs[seq] = calibration dict of the sequence.
    """
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append(json.loads(r['Target']))
    rows.sort(key=lambda t: (t['sequence'], t['frame']))
    gt, calibs = {}, {}
    for t in rows:
        objs = [dict(id=str(o['id']), cls=o['cls'], xyz=list(o['xyz']), status='TRACK') for o in t['targets']]
        objs += [dict(id=str(o['id']), cls=o['cls'], xyz=list(o['xyz']), status='IGNORE') for o in t['ignore']]
        gt.setdefault(t['sequence'], []).append(objs)
        calibs.setdefault(t['sequence'], t['calibration'])
    return [t['Id'] for t in rows], gt, calibs


def official_scope(calibs):
    fns = {seq: scope_from_calibration(c) for seq, c in calibs.items()}
    return lambda seq, xyz: fns[seq](xyz)


def score_frames(frames, solution=DEV_SOLUTION):
    """frames: list of (frame_id, objects) as written to a submission. Returns hota.evaluate output."""
    ids, gt, calibs = load_solution(solution)
    by_id = dict(frames)
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError('%d Development frames missing, e.g. %s' % (len(missing), missing[0]))
    pred = {}
    for fid in ids:
        pred.setdefault(sequence_of(fid), []).append(by_id[fid])
    return evaluate(gt, pred, official_scope(calibs))


def score_submission(path, solution=DEV_SOLUTION):
    return score_frames(read_submission(path), solution)
