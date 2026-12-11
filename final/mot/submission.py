"""Kaggle submission format: Id,PredictionString.

PredictionString is a JSON array holding exactly one string; the string is a flat list of
5-token records `track_id class x y z` (current-ego frame, metres). Empty frame: [""].
Example: S01_00000,"[""a Car 12.5 0.4 -0.5 b Scooter 20 -2 -0.8""]"
"""
import csv
import json
import math

CLASSES = ('Car', 'Scooter')


def format_prediction(objects, decimals=3):
    """objects: iterable of (track_id, cls, x, y, z)."""
    parts = []
    for tid, cls, x, y, z in objects:
        tid = str(tid)
        if not tid or any(ch.isspace() for ch in tid):
            raise ValueError('track_id must be a non-empty token without spaces: %r' % tid)
        if cls not in CLASSES:
            raise ValueError('unknown class %r' % cls)
        parts.append('%s %s %.*f %.*f %.*f' % (tid, cls, decimals, x, decimals, y, decimals, z))
    return json.dumps([' '.join(parts)])


def parse_prediction(text):
    """Return a list of (track_id, cls, x, y, z); raise ValueError on malformed input."""
    arr = json.loads(text)
    if not isinstance(arr, list) or len(arr) != 1 or not isinstance(arr[0], str):
        raise ValueError('PredictionString must be a JSON array with exactly one string')
    toks = arr[0].split()
    if len(toks) % 5:
        raise ValueError('token count %d is not a multiple of 5' % len(toks))
    out = []
    for k in range(0, len(toks), 5):
        tid, cls = toks[k], toks[k + 1]
        if cls not in CLASSES:
            raise ValueError('unknown class %r' % cls)
        xyz = [float(v) for v in toks[k + 2:k + 5]]
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError('non-finite coordinate in record %s' % tid)
        out.append((tid, cls, *xyz))
    return out


def sequence_of(frame_id):
    """'S01_00000' -> 'S01' (everything before the last underscore)."""
    return frame_id.rsplit('_', 1)[0]


def write_submission(path, frames):
    """frames: ordered list of (frame_id, objects)."""
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(['Id', 'PredictionString'])
        for frame_id, objects in frames:
            w.writerow([frame_id, format_prediction(objects)])


def read_submission(path):
    """Return ordered list of (frame_id, objects)."""
    with open(path, newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        header = next(r)
        if header != ['Id', 'PredictionString']:
            raise ValueError('bad header %r' % header)
        return [(row[0], parse_prediction(row[1])) for row in r]


def validate_submission(path, required_ids=None):
    """Self-check before upload (the official validator stays authoritative).

    Checks: header, parse of every row, unique Ids, exact Id set (if given), per-sequence
    consistent class for each track id, no duplicate track id inside one frame.
    Returns a list of error strings (empty = ok).
    """
    errors = []
    try:
        frames = read_submission(path)
    except Exception as exc:  # noqa: BLE001 - report any parse failure
        return ['parse error: %s' % exc]
    ids = [fid for fid, _ in frames]
    if len(ids) != len(set(ids)):
        errors.append('duplicate Ids')
    if required_ids is not None:
        missing = set(required_ids) - set(ids)
        extra = set(ids) - set(required_ids)
        if missing:
            errors.append('%d missing Ids, e.g. %s' % (len(missing), sorted(missing)[:3]))
        if extra:
            errors.append('%d unexpected Ids, e.g. %s' % (len(extra), sorted(extra)[:3]))
    cls_of = {}
    for fid, objects in frames:
        seq = sequence_of(fid)
        seen = set()
        for tid, cls, *_ in objects:
            if tid in seen:
                errors.append('%s: track id %s appears twice' % (fid, tid))
            seen.add(tid)
            prev = cls_of.setdefault((seq, tid), cls)
            if prev != cls:
                errors.append('%s: track %s changes class %s -> %s' % (fid, tid, prev, cls))
    return errors
