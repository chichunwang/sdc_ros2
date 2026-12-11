"""Strictly online pipeline: frame t -> cached per-frame detection/depth -> 3D lift -> tracker -> output.

`run_sequence` is a generator over frames; the tracker object is created fresh per sequence and the
output for frame t is yielded (final) before frame t+1 is read.
"""
import time
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np

from .dataset import iter_frames
from .egopose import PoseExtrapolator
from .lift import LiftParams, NetSelfCal, lift_frame
from .tracker import OnlineTracker, TrackerConfig


@dataclass
class MeasNoise:
    lat: tuple = (0.20, 0.010)    # lateral std (m) = a + b * range
    up: tuple = (0.15, 0.005)     # vertical std (m)
    ray_floor: float = 0.03       # minimum relative std along the ray


@dataclass
class Timing:
    meas: str = 'released'        # pose / time of the image: 'released' (pose as given, frame ts) | 'cam' (extrapolated to camera ts)
    out: str = 'released'         # output ego frame / time: 'released' | 'frame' (extrapolated to frame ts) | 'cam'


@dataclass
class PipelineConfig:
    det_tag: str = 'yolo11x_1440'
    depth_tag: str = 'dav2L_518'
    pro_tag: str = 'depthpro'     # second depth cache, loaded only when lift.pro_classes is non-empty
    flow_tag: str = ''            # per-detection optical-flow motion cache (outputs/cache/flow/<tag>, scripts/cache_flow.py),
                                  # '' = off; each frame's entry uses only that image and the previous one
    seg_tag: str = ''             # per-frame semantic cache (outputs/cache/seg/<tag>), '' = off; gives the road share
                                  # under each detection's ground contact
    lift: LiftParams = field(default_factory=LiftParams)
    noise: MeasNoise = field(default_factory=MeasNoise)
    tracker: TrackerConfig = field(default_factory=lambda: TrackerConfig(assoc='iou', activity='kf', rider_mode='suffice', rider_min_ratio=0.8,
                                                                         max_out_range=55.0))
    timing: Timing = field(default_factory=Timing)


# Named ablation variants (each one change relative to the default PipelineConfig()).
def variant(name):
    cfg = PipelineConfig()
    if name in ('', 'default'):
        return cfg
    for part in name.split('+'):
        if part == 'kfgate':         # activity test: KF velocity chi2 (default)
            cfg.tracker.activity = 'kf'
        elif part == 'lrt':          # activity test: static-vs-CV likelihood ratio
            cfg.tracker.activity = 'lrt'
        elif part == 'maha':           # v0.1 association: pure 3D Mahalanobis
            cfg.tracker.assoc = 'maha'
        elif part.startswith('lane='):
            cfg.tracker.lane_mode = part[5:]
        elif part.startswith('det='):
            cfg.det_tag = part[4:]
        elif part.startswith('truck='):
            cfg.lift.truck_as_car = float(part[6:])
        elif part.startswith('cues='):   # e.g. cues=ground,height
            cfg.lift.use = tuple(part[5:].split(','))
        elif part.startswith('meas_t='):
            cfg.timing.meas = part[7:]
        elif part.startswith('out_t='):
            cfg.timing.out = part[6:]
        elif part.startswith('pro='):    # e.g. pro=Scooter : add the Depth Pro cue for these classes
            cfg.lift.pro_classes = tuple(c for c in part[4:].split(',') if c)
        elif part.startswith('img='):     # static-camera image-motion cue: suffice | veto | both
            cfg.tracker.img_mode = part[4:]
        elif part.startswith('flow='):    # optical-flow motion cache tag, e.g. flow=raft_l
            cfg.flow_tag = part[5:]
        elif part.startswith('seg='):     # semantic cache tag, e.g. seg=m2f_cs
            cfg.seg_tag = part[4:]
        elif part == 'headoff':      # heading-aware centre offset along the camera ray
            cfg.tracker.heading_offset = True
        elif part == 'selfcal':      # online net-depth scale self-calibration
            cfg.lift.net_selfcal = True
        elif part.startswith('lift.'):   # generic LiftParams field, e.g. lift.selfcal_prior=60
            k, v = part[5:].split('=')
            cur = getattr(cfg.lift, k)
            setattr(cfg.lift, k, type(cur)(v))
        elif part == 'nogate':
            cfg.tracker.activity_gate = False
        elif '=' in part:            # generic tracker field, e.g. v_active=1.5
            k, v = part.split('=')
            cur = getattr(cfg.tracker, k)
            setattr(cfg.tracker, k, type(cur)(v))
        else:
            raise ValueError('unknown variant part %r' % part)
    return cfg


def meas_cov(xyz, cam_center, rel_sig, nz):
    ray = xyz - cam_center
    r = max(np.linalg.norm(ray), 1e-3)
    u = ray / r
    lat = np.cross([0.0, 0.0, 1.0], u)
    lat /= max(np.linalg.norm(lat), 1e-6)
    up = np.cross(u, lat)
    s = [max(rel_sig, nz.ray_floor) * r, nz.lat[0] + nz.lat[1] * r, nz.up[0] + nz.up[1] * r]
    B = np.stack([u, lat, up], axis=1)
    return B @ np.diag(np.square(s)) @ B.T


def road_share(lab, box, width):
    """Share of Cityscapes 'road' (train id 0) just under the box bottom (central half of the box width)."""
    if lab is None:
        return 0.0
    sc = lab.shape[1] / float(width)
    x1, y1, x2, y2 = box
    w = x2 - x1
    ys = slice(max(int((y2 - 2) * sc), 0), max(int((y2 + 6) * sc) + 1, 0))
    xs = slice(max(int((x1 + 0.25 * w) * sc), 0), max(int((x2 - 0.25 * w) * sc) + 1, 0))
    v = lab[ys, xs]
    return float((v == 0).mean()) if v.size else 0.0


def load_seg(cfg, seq):
    root = Path(__file__).resolve().parents[1]
    z = np.load(root / 'outputs/cache/seg' / cfg.seg_tag / ('%s.npz' % seq))
    return dict(zip(z['ids'], z['labels']))


def load_flow(cfg, seq):
    root = Path(__file__).resolve().parents[1]
    import json
    d = json.loads((root / 'outputs/cache/flow' / cfg.flow_tag / ('%s.json' % seq)).read_text())['frames']
    return {k: (v['dt'], np.array(v['boxes'], float).reshape(len(v['boxes']), -1)) for k, v in d.items()}


def flow_feature(entry, box, z_eq=None):
    """(r_par, r_perp, plx, dt, z_raw, z_eq) of the cached box equal to `box` (same merge), or None.
    z_eq: the measurement's fused depth expressed in raw-network units (the scale of the cached static prediction)."""
    if entry is None:
        return None
    dt, B = entry
    if not len(B):
        return None
    i = int(np.argmin(np.abs(B[:, :4] - np.asarray(box)).max(1)))
    if np.abs(B[i, :4] - np.asarray(box)).max() > 0.6:
        return None
    z_raw = float(B[i, 7]) if B.shape[1] > 7 else np.nan
    return float(B[i, 4]), float(B[i, 5]), float(B[i, 6]), float(dt), z_raw, np.nan if z_eq is None else float(z_eq)


def run_sequence(dataset, role, seq, cfg, dets, depth, depth_pro=None, seg=None):
    """Yield (frame, measurements, outputs, timing_ms) for one sequence, strictly in time order.
    seg: frame id -> semantic label map (only that frame's map is used at each step)."""
    tracker = None
    if seg is None and cfg.seg_tag:
        seg = load_seg(cfg, seq)
    flow = load_flow(cfg, seq) if cfg.flow_tag else None
    for fr in iter_frames(dataset, role, only_seq=[seq]):
        t0 = time.perf_counter()
        if fr.is_start:
            tracker = OnlineTracker(cfg.tracker)     # fresh state per sequence
            ext = PoseExtrapolator()
            selfcal = NetSelfCal(cfg.lift) if cfg.lift.net_selfcal else None
        ext.push(fr.pose_ts_ns * 1e-9, fr.T_ref_ego)
        if cfg.timing.meas == 'cam':
            t_meas, T_meas = fr.camera_timestamp_ns, ext.at(fr.camera_timestamp_ns * 1e-9)
        else:
            t_meas, T_meas = fr.timestamp_ns, fr.T_ref_ego
        if cfg.timing.out == 'frame':
            t_out, T_out = fr.timestamp_ns, ext.at(fr.timestamp_ns * 1e-9)
        elif cfg.timing.out == 'cam':
            t_out, T_out = fr.camera_timestamp_ns, ext.at(fr.camera_timestamp_ns * 1e-9)
        else:
            t_out, T_out = fr.timestamp_ns, fr.T_ref_ego
        R, t = fr.calib.T_cam_ego[:3, :3], fr.calib.T_cam_ego[:3, 3]
        cam_c = -R.T @ t
        meas = lift_frame(dets[fr.id], fr.calib, depth.get(fr.id) if depth is not None else None, cfg.lift, selfcal,
                          depth_pro.get(fr.id) if depth_pro is not None else None)
        t1 = time.perf_counter()
        lab = seg.get(fr.id) if seg is not None else None
        fe = flow.get(fr.id) if flow is not None else None
        tdets = [(m.cls, m.xyz, m.score, meas_cov(m.xyz, cam_c, m.rel_sig, cfg.noise), m.box, m.rider,
                  road_share(lab, m.box, fr.calib.width),
                  flow_feature(fe, m.box, (m.zc - cfg.lift.geom[m.cls].b_net) / cfg.lift.geom[m.cls].s_net)) for m in meas]
        cam = (fr.calib.T_cam_ego, fr.calib.K, fr.calib.D)
        out = tracker.step(t_meas, T_meas, tdets, duplicate=fr.duplicate, cam=cam, out_pose=T_out, out_ts_ns=t_out)
        t2 = time.perf_counter()
        yield fr, meas, out, dict(lift_ms=1e3 * (t1 - t0), track_ms=1e3 * (t2 - t1))
