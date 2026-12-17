"""Frame-by-frame dataset reader (own implementation; the starter's dataset.py is not copied).

`iter_frames` is a generator: frame t is yielded before frame t+1 is read, and each frame only
carries its own image path, calibration and the ego pose valid at that frame.
"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    '01': ROOT / 'data/track01/dataset_track01',
    '02': ROOT / 'data/track02/dataset_track02',
}


@dataclass
class Calib:
    K: np.ndarray
    D: np.ndarray
    T_cam_ego: np.ndarray
    width: int
    height: int


@dataclass
class Frame:
    id: str
    seq: str
    index: int
    timestamp_ns: int
    camera_timestamp_ns: int
    pose_age_ms: float
    pose_ts_ns: int            # header stamp of the released (zero-order-hold) pose
    image_path: Path
    image_sha256: str
    duplicate: bool            # same image hash as the previous frame of this sequence
    T_ref_ego: np.ndarray      # p_reference = T_ref_ego @ p_ego
    calib: Calib
    is_start: bool


def load_calib(dataset, seq):
    c = json.loads((Path(dataset) / 'calibration' / ('%s.json' % seq)).read_text())
    return Calib(np.array(c['K'], float), np.array(c['D'], float),
                 np.array(c['T_camera_from_ego'], float), int(c['width']), int(c['height']))


def _rows(dataset, role):
    with open(Path(dataset) / 'frames.csv', newline='') as src:
        for row in csv.DictReader(src):
            if row['role'] == role:
                yield row


def frame_rows(dataset, role):
    """Materialised manifest for offline tools only."""
    return list(_rows(dataset, role))


def iter_poses(path):
    """Consume the official pose array one JSON object at a time, including nested fields."""
    with open(path, 'rb', buffering=0) as src:
        prefix = bytearray()
        while True:
            ch = src.read(1)
            if not ch or len(prefix) > 65536:
                raise ValueError(f'Missing pose array in {path}')
            prefix += ch
            if ch == b'[' and prefix[:-1].rstrip().endswith(b':') and prefix[:-1].rstrip()[:-1].rstrip().endswith(b'"frames"'):
                break
        while True:
            ch = src.read(1)
            while ch and ch in b' \t\r\n,':
                ch = src.read(1)
            if ch == b']':
                return
            if ch != b'{':
                raise ValueError(f'Invalid pose entry in {path}')
            data = bytearray(ch)
            depth, quoted, escaped = 1, False, False
            while depth:
                ch = src.read(1)
                if not ch or len(data) > 1048576:
                    raise ValueError(f'Truncated or oversized pose entry in {path}')
                data += ch
                if escaped:
                    escaped = False
                elif quoted and ch == b'\\':
                    escaped = True
                elif ch == b'"':
                    quoted = not quoted
                elif not quoted:
                    depth += (ch == b'{') - (ch == b'}')
            yield json.loads(data)


def sequences(dataset, role):
    seen = []
    for r in frame_rows(dataset, role):
        if r['sequence'] not in seen:
            seen.append(r['sequence'])
    return seen


def per_image_results(frames, infer):
    """Yield one read-only result per frame for a deterministic single-image model.

    Keep only the preceding result. Reusing it requires consecutive frames with
    the same image hash and calibration in this sequence. Never use this helper
    for tracking, flow, or pose/time-dependent computation.
    """
    prev = result = None
    for fr in frames:
        repeat = (prev is not None and fr.duplicate and not fr.is_start and fr.seq == prev.seq
                  and fr.index == prev.index + 1 and fr.image_sha256 and fr.image_sha256 == prev.image_sha256
                  and fr.calib is prev.calib)
        if not repeat:
            result = infer(fr.image_path, fr.calib)
        yield fr, result
        prev = fr


def iter_frames(dataset, role, only_seq=None):
    dataset = Path(dataset)
    rows = _rows(dataset, role)
    cur_seq, calib, poses, prev_sha = None, None, None, None
    for r in rows:
        seq = r['sequence']
        if only_seq and seq not in only_seq:
            continue
        start = seq != cur_seq
        if start:
            cur_seq = seq
            calib = load_calib(dataset, seq)
            poses = iter_poses(dataset / 'ego_pose' / (seq + '.json'))
            prev_sha = None
        p = next(poses, None)
        if p is None or p['Id'] != r['Id'] or p.get('timestamp_ns', int(r['timestamp_ns'])) != int(r['timestamp_ns']):
            raise ValueError('Pose order or timestamp mismatch at ' + r['Id'])
        sha = r['image_sha256']
        yield Frame(id=r['Id'], seq=seq, index=int(r['frame']), timestamp_ns=int(r['timestamp_ns']),
                    camera_timestamp_ns=int(p.get('camera_timestamp_ns', r['timestamp_ns'])),
                    pose_age_ms=float(p.get('source_pose_age_ms', 0.0)),
                    pose_ts_ns=int(p.get('source_pose_header_timestamp_ns', r['timestamp_ns'])),
                    image_path=dataset / r['image'], image_sha256=sha, duplicate=(sha == prev_sha),
                    T_ref_ego=np.array(p['T_reference_from_ego'], float), calib=calib, is_start=start)
        prev_sha = sha
