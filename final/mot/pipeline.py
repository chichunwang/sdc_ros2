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
from .lift import CueBias, LiftParams, NetSelfCal, lift_frame
from .tracker import OnlineTracker, TrackerConfig


@dataclass
class MeasNoise:
    lat: tuple = (0.20, 0.010)    # lateral std (m) = a + b * range
    up: tuple = (0.15, 0.005)     # vertical std (m)
    ray_floor: float = 0.03       # minimum relative std along the ray


@dataclass
class Timing:
    meas: str = 'released'        # pose / time of the image: 'released' (pose as given, frame ts) | 'cam' (extrapolated to camera ts)
                                  # | 'camobj' (camera ts for the object state, released pose)
                                  # | 'camfr' (camera ts; released pose = ego at frame ts, moved to the camera ts)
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
    flow_geom: dict = None          # depth=<tag>: geometry whose s_net / b_net convert the fused depth into the raw units
                                    # of the flow cache's depth (cache_flow.py uses dav2L_518); None = the lift in use
    lift_static: LiftParams = None  # Track01: lift parameters used instead of `lift` while the ego is static (speed from
                                    # the last two distinct released poses < 1 m/s); None = always `lift`
    noise: MeasNoise = field(default_factory=MeasNoise)
    tracker: TrackerConfig = field(default_factory=lambda: TrackerConfig(assoc='iou', activity='kf', rider_mode='suffice', rider_min_ratio=0.8,
                                                                         max_out_range=55.0))
    timing: Timing = field(default_factory=Timing)


# Named ablation variants (each one change relative to the default PipelineConfig()).
def variant(name):
    cfg = PipelineConfig()
    if name in ('', 'default'):
        return cfg
    static_geom = None
    net_tag, geom_set = None, 'frame'
    for part in name.split('+'):
        if part == 'kfgate':         # activity test: KF velocity chi2 (default)
            cfg.tracker.activity = 'kf'
        elif part == 'lrt':          # activity test: static-vs-CV likelihood ratio
            cfg.tracker.activity = 'lrt'
        elif part == 'maha':           # v0.1 association: pure 3D Mahalanobis
            cfg.tracker.assoc = 'maha'
        elif part.startswith('lane='):
            cfg.tracker.lane_mode = part[5:]
        elif part.startswith('geom='):   # depth-cue constants: frame (default) | cap (capture time, use with meas_t=camfr)
            from .lift import GEOM_SETS
            cfg.lift.geom = GEOM_SETS[part[5:]]()
            geom_set = part[5:]
        elif part.startswith('depth='):  # other network-depth cache with its own net-cue constants (lift.NET_SETS), e.g. moge2
            net_tag = part[6:]
        elif part.startswith('geom_static='):   # depth-cue constants used only while the ego is static, e.g. cappos
            static_geom = part[12:]               # applied after all parts, so later lift.* parts reach it too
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
    if net_tag is not None:
        from .lift import net_geom
        cfg.depth_tag = net_tag
        cfg.flow_geom = cfg.lift.geom   # the flow cache's z_raw is raw DAv2 depth: keep converting with its constants
        cfg.lift.geom = net_geom(cfg.lift.geom, net_tag, 'cap' if geom_set in ('cap', 'cappos') else 'frame')
    if static_geom is not None:
        from dataclasses import replace
        from .lift import GEOM_SETS, net_geom
        geom = GEOM_SETS[static_geom]()
        if net_tag is not None:     # the static-ego sets are capture-time position constants -> capture-time net fit
            geom = net_geom(geom, net_tag, 'cap' if static_geom in ('cap', 'cappos') else 'frame')
        cfg.lift_static = replace(cfg.lift, geom=geom)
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


# Signed Dev error table of the DAv2 network depth cue (dav2L_518, frame-time constants), log(z_net / z_true) per
# sig_net knot: (z knots, median mu, lower semi-spread s_lo = q50 - q16, upper semi-spread s_hi = q84 - q50).
# Same pairs, inlier rule, affine constants and range bins as the lift's sig_net table (scripts/t2/net_err_signed.py).
# sig_net is 1.4826 x median |log error| about ZERO, so the network's one-sided compression of far depths (cars: mu
# -0.12 at 35 m, -0.24 at 43 m, while q84 stays near 0) is folded into a symmetric 0.17 / 0.36. For a static object
# the flow ratio rho = z_net / z_true - 1, so its band is [exp(mu - k s_lo) - 1, exp(mu + k s_hi) - 1]
# (TrackerConfig.flow_rho_signed).
FLOW_NET_ERR = {
    'Car': ((7.8, 14.9, 25.8, 35.0, 43.3), (-0.021, 0.0, 0.019, -0.117, -0.242), (0.102, 0.02, 0.04, 0.146, 0.214),
            (0.064, 0.04, 0.029, 0.13, 0.189)),
    'Scooter': ((7.7, 14.7, 26.3, 34.2, 45.6), (-0.025, -0.005, 0.025, -0.026, -0.051),
                (0.049, 0.041, 0.056, 0.047, 0.026), (0.087, 0.036, 0.035, 0.054, 0.035)),
}


def net_err_band(cls, z):
    """(mu, s_lo, s_hi) of the network depth's signed log error at depth z (FLOW_NET_ERR, clamped beyond the knots)."""
    t = FLOW_NET_ERR.get(cls)
    if t is None:
        return (np.nan, np.nan, np.nan)
    return tuple(float(np.interp(z, t[0], v)) for v in t[1:])


def flow_feature(entry, box, z_eq=None, sig_raw=np.nan, band=(np.nan, np.nan, np.nan)):
    """(r_par, r_perp, plx, dt, z_raw, z_eq, sig_raw, band) of the cached box equal to `box` (same merge), or None.
    z_eq: the measurement's fused depth expressed in raw-network units (the scale of the cached static prediction).
    sig_raw: relative std of the network depth the static prediction is made with (its Dev error table at this depth).
    band: (mu, s_lo, s_hi) of that network depth's signed log error at this depth (net_err_band)."""
    if entry is None:
        return None
    dt, B = entry
    if not len(B):
        return None
    i = int(np.argmin(np.abs(B[:, :4] - np.asarray(box)).max(1)))
    if np.abs(B[i, :4] - np.asarray(box)).max() > 0.6:
        return None
    z_raw = float(B[i, 7]) if B.shape[1] > 7 else np.nan
    return (float(B[i, 4]), float(B[i, 5]), float(B[i, 6]), float(dt), z_raw, np.nan if z_eq is None else float(z_eq),
            float(sig_raw), tuple(float(v) for v in band))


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
            extf, last_T = PoseExtrapolator(), None   # 'camfr': released poses taken as valid at the frame time
            last_lag_ns = 0                             # 'lagstatic': capture lag of the latest distinct image
            selfcal = NetSelfCal(cfg.lift) if cfg.lift.net_selfcal else None
            cuebias = CueBias(cfg.lift) if cfg.lift.cue_bias_n > 0 else None   # per-sequence state
        ext.push(fr.pose_ts_ns * 1e-9, fr.T_ref_ego)
        if cfg.timing.meas == 'camfr' and (last_T is None or not np.array_equal(fr.T_ref_ego, last_T)):
            extf.push(fr.timestamp_ns * 1e-9, fr.T_ref_ego)       # a repeated (zero-order-hold) pose is not a new sample
            last_T = fr.T_ref_ego
        if cfg.timing.meas == 'cam':
            t_meas, T_meas = fr.camera_timestamp_ns, ext.at(fr.camera_timestamp_ns * 1e-9)
        elif cfg.timing.meas == 'camfr':
            # image captured at camera_timestamp_ns; the released pose of each frame is taken as the ego pose at the frame
            # time, so the measurement pose is that pose moved (causally, last twist) to the capture time; the object
            # state is filtered at the capture time and extrapolated to the frame time at output (dt_out)
            t_meas, T_meas = fr.camera_timestamp_ns, extf.at(fr.camera_timestamp_ns * 1e-9)
        elif cfg.timing.meas == 'camobj':
            # the image was captured at camera_timestamp_ns (M02 / S01 / S02: on average 52 ms before the frame time,
            # -80..+80 ms): the object state is filtered at the capture time and extrapolated with its own velocity to
            # the frame time at output (dt_out); the ego pose stays the released one
            t_meas, T_meas = fr.camera_timestamp_ns, fr.T_ref_ego
        else:
            t_meas, T_meas = fr.timestamp_ns, fr.T_ref_ego
        if not fr.duplicate:
            last_lag_ns = fr.timestamp_ns - fr.camera_timestamp_ns
        v_ego = float(np.linalg.norm(ext.xi[1])) if ext.xi is not None else 0.0   # ego speed, last two distinct poses
        if cfg.timing.out == 'lagstatic':
            # static camera (ego speed from the last two distinct released poses < 1 m/s): the filter treats each image
            # as taken at its frame time, but it was captured last_lag_ns earlier (M02 / S01 / S02: median 52 ms,
            # -80..+80; a repeated image keeps the lag of its capture). The reported position is extrapolated with the
            # object's velocity by that lag. Pose and filter are unchanged, so the activity decisions are identical.
            t_out, T_out = fr.timestamp_ns + (last_lag_ns if v_ego < 1.0 else 0), fr.T_ref_ego
        elif cfg.timing.out == 'frame':
            t_out, T_out = fr.timestamp_ns, ext.at(fr.timestamp_ns * 1e-9)
        elif cfg.timing.out == 'cam':
            t_out, T_out = fr.camera_timestamp_ns, ext.at(fr.camera_timestamp_ns * 1e-9)
        else:
            t_out, T_out = fr.timestamp_ns, fr.T_ref_ego
        R, t = fr.calib.T_cam_ego[:3, :3], fr.calib.T_cam_ego[:3, 3]
        cam_c = -R.T @ t
        # static-ego lift only with a known ego speed (frame 0 of a moving sequence has no twist yet)
        lp = cfg.lift_static if cfg.lift_static is not None and ext.xi is not None and v_ego < 1.0 else cfg.lift
        fg = cfg.flow_geom if cfg.flow_geom is not None else lp.geom
        meas = lift_frame(dets[fr.id], fr.calib, depth.get(fr.id) if depth is not None else None, lp, selfcal,
                          depth_pro.get(fr.id) if depth_pro is not None else None, cuebias=cuebias)
        t1 = time.perf_counter()
        lab = seg.get(fr.id) if seg is not None else None
        fe = flow.get(fr.id) if flow is not None else None
        tdets = [(m.cls, m.xyz, m.score, meas_cov(m.xyz, cam_c, m.rel_sig, cfg.noise), m.box, m.rider,
                  road_share(lab, m.box, fr.calib.width),
                  flow_feature(fe, m.box, (m.zc - fg[m.cls].b_net) / fg[m.cls].s_net,
                               float(np.interp(m.zc, *fg[m.cls].sig_net)), net_err_band(m.cls, m.zc))) for m in meas]
        cam = (fr.calib.T_cam_ego, fr.calib.K, fr.calib.D)
        out = tracker.step(t_meas, T_meas, tdets, duplicate=fr.duplicate, cam=cam, out_pose=T_out, out_ts_ns=t_out)
        t2 = time.perf_counter()
        yield fr, meas, out, dict(lift_ms=1e3 * (t1 - t0), track_ms=1e3 * (t2 - t1))
