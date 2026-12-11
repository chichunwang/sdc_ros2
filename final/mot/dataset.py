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


def frame_rows(dataset, role):
    with open(Path(dataset) / 'frames.csv', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['role'] == role]
    return rows


def sequences(dataset, role):
    seen = []
    for r in frame_rows(dataset, role):
        if r['sequence'] not in seen:
            seen.append(r['sequence'])
    return seen


def iter_frames(dataset, role, only_seq=None):
    dataset = Path(dataset)
    rows = frame_rows(dataset, role)
    cur_seq, calib, poses, prev_sha = None, None, None, None
    for r in rows:
        seq = r['sequence']
        if only_seq and seq not in only_seq:
            continue
        start = seq != cur_seq
        if start:
            cur_seq = seq
            calib = load_calib(dataset, seq)
            pj = json.loads((dataset / 'ego_pose' / ('%s.json' % seq)).read_text())
            # indexed by Id; only the entry of the current frame is ever read below
            poses = {p['Id']: p for p in pj['frames']}
            prev_sha = None
        p = poses[r['Id']]
        sha = r['image_sha256']
        yield Frame(id=r['Id'], seq=seq, index=int(r['frame']), timestamp_ns=int(r['timestamp_ns']),
                    camera_timestamp_ns=int(p.get('camera_timestamp_ns', r['timestamp_ns'])),
                    pose_age_ms=float(p.get('source_pose_age_ms', 0.0)),
                    pose_ts_ns=int(p.get('source_pose_header_timestamp_ns', r['timestamp_ns'])),
                    image_path=dataset / r['image'], image_sha256=sha, duplicate=(sha == prev_sha),
                    T_ref_ego=np.array(p['T_reference_from_ego'], float), calib=calib, is_start=start)
        prev_sha = sha
