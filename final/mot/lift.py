"""2D detections -> Car / Scooter measurements with a 3D centre in the current ego frame.

Steps per frame (uses only this frame's image-derived data and the fixed calibration):
1. class mapping: COCO car -> Car; motorcycle / bicycle -> Scooter. A person box that sits on a
   motorcycle is merged into it (rider + scooter is one object). Cross-class duplicates are removed.
2. three independent depth cues for the camera depth z_c of the object's 3D centre:
   - ground: ray through the undistorted bottom-centre of the box hits the road plane z = -h_g
     (ego frame), then the centre lies `off` metres further along the horizontal ray;
   - height: z_c = H / h_n with h_n the normalised box height (pinhole, class height prior H);
   - net: monocular metric depth network sampled inside the box, z_c = s * d + b.
3. fusion in log-depth with inverse-variance weights; each cue's relative std grows with range
   and the cue is dropped when its box edge is truncated by the image border.
4. the centre is placed on the ray through (u_c, y1 + kappa * h) at the fused z_c.
All model constants live in `LiftParams` and are calibrated on the Development set (M02).
"""
from collections import deque
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

CAR, SCOOTER = 'Car', 'Scooter'
COCO_TO_CLS = {2: CAR, 3: SCOOTER, 1: SCOOTER}


@dataclass
class ClassGeom:
    kappa: float          # centre row inside the box (0 = top, 1 = bottom)
    h_ground: float       # road plane height below the ego origin (m)
    off: float            # horizontal distance from the bottom-front point to the centre (m)
    H: float              # metric height prior for the box height (m)
    s_net: float          # scale for network depth
    b_net: float          # offset for network depth (m)
    sig_ground: tuple     # (z knots, relative std) piecewise-linear table, fitted on Dev
    sig_height: tuple
    sig_net: tuple
    # optional second monocular network (Depth Pro), used only for classes in LiftParams.pro_classes
    s_pro: float = 1.0
    b_pro: float = 0.0
    sig_pro: tuple = None


def _default_geom():
    # Fitted on Dev M02 by scripts/calibrate_lift.py (det yolo11x_1440, depth dav2L_518), 2026-12-10.
    return {
        CAR: ClassGeom(
            kappa=0.423, h_ground=1.78, off=1.8, H=1.605, s_net=0.6537, b_net=0.572,
            sig_ground=((8.0, 14.9, 25.8, 35.0, 43.3), (0.058, 0.039, 0.054, 0.126, 0.188)),
            sig_height=((8.0, 14.9, 25.8, 35.0, 43.3), (0.318, 0.051, 0.045, 0.092, 0.164)),
            sig_net=((7.8, 14.9, 25.8, 35.0, 43.3), (0.077, 0.024, 0.041, 0.174, 0.358))),
        SCOOTER: ClassGeom(
            kappa=0.461, h_ground=1.85, off=1.0, H=1.61, s_net=0.6011, b_net=-0.318,
            sig_ground=((7.7, 14.7, 26.3, 34.2, 45.6), (0.033, 0.048, 0.041, 0.058, 0.153)),
            sig_height=((7.7, 14.7, 26.3, 34.2, 45.6), (0.151, 0.035, 0.025, 0.034, 0.126)),
            sig_net=((7.7, 14.7, 26.3, 34.2, 45.6), (0.091, 0.041, 0.056, 0.059, 0.078)),
            # Depth Pro (apple/DepthPro-hf, focal-rescaled), same calibration script, --depth depthpro
            s_pro=1.0965, b_pro=-0.302,
            sig_pro=((7.7, 14.7, 26.3, 34.2, 45.6), (0.089, 0.062, 0.061, 0.039, 0.051))),
    }


@dataclass
class LiftParams:
    geom: dict = field(default_factory=_default_geom)
    use: tuple = ('ground', 'height', 'net')
    min_score: float = 0.05
    nms_iou: float = 0.7
    rider_overlap: float = 0.5
    border: float = 3.0           # px: an edge this close to the image border is truncated
    truck_as_car: float = 0.0     # >0: COCO truck boxes become Car with score x this factor (no height cue)
    # online per-sequence self-calibration of the network depth scale against the ground-plane cue
    pro_classes: tuple = ()       # classes that also use the Depth Pro cue (needs the depthpro cache)
    net_selfcal: bool = False
    selfcal_prior: float = 30.0   # pseudo-count shrinking the log-scale correction towards 0
    selfcal_window: int = 300     # most recent samples per class
    selfcal_z: tuple = (8.0, 35.0)
    selfcal_min_score: float = 0.5
    selfcal_max: float = 0.3      # clip of |log-scale correction|
    selfcal_ref: str = 'ground'   # reference cue: 'ground' corrects net/pro towards the ground cue (v0.6);
                                  # 'net' corrects the ground cue towards the network depth (road slope / pitch)
    # Track02: occlusion-aware network depth. In queues the box of a car partly hidden by a nearer vehicle contains the
    # occluder's pixels, so the median network depth reads the occluder (Dev M02, Car boxes > 50 % covered by a box
    # whose bottom is lower: net cue -28 % in log depth, ground / height cues unbiased). With occ_mask the pixels of
    # nearer boxes (bottom edge lower by > occ_dy px) are excluded from the depth sample; if less than occ_min_frac of
    # the sampling window stays visible, the net cue is dropped.
    occ_mask: bool = False
    occ_dy: float = 2.0
    occ_min_frac: float = 0.2
    occ_other_score: float = 0.3  # COCO person / bus / truck boxes at or above this score also count as occluders
    # Track02: beyond the last calibrated range knot (Dev GT ends near 50 m) np.interp clamps the cue error tables, so a
    # 70 m car gets the 43 m errors (Car fused ~12 %) although its ground cue reads 80-190 m on Test M01 (road slope:
    # the box bottom sits < 1 deg below the horizon). Geometric cues lose accuracy ~linearly with range (dz/z ~ z dtheta /
    # h for the ground ray, ~ z dpx / (f H) for the box height), so with sig_extrap the tables are extrapolated linearly
    # with their last slope: far measurements then carry a realistic, large ray covariance into the tracker.
    sig_extrap: bool = False
    # Track02: far ground-cue gate. Ground depth ~ h / tan(theta): beyond ~40 m the box bottom is < 2.5 deg below the
    # horizon and a road slope / pitch change of a fraction of a degree moves it by tens of metres (Test M01: ground cue
    # 80-190 m for a parked car whose height cue reads 67 -> 40 m as the ego approaches 65 -> 41 m). With
    # ground_gate_z > 0 the ground cue is dropped when it reads beyond ground_gate_z and disagrees with the box-height cue
    # by more than ground_gate_tol in log depth.
    ground_gate_z: float = 0.0
    ground_gate_tol: float = 0.2
    occ_cls: str = 'Car'          # classes (comma list) that use the mask: a thin scooter box minus its occluder is
                                  # mostly background, so masking pushes scooters far (Dev: net +0.8 log)

    def to_dict(self):
        d = asdict(self)
        return d


@dataclass
class Measurement:
    cls: str
    score: float
    box: tuple            # merged x1, y1, x2, y2 (raw image pixels)
    xyz: np.ndarray       # centre in current ego frame
    zc: float             # fused camera depth
    cues: dict            # cue -> camera depth (nan when unavailable)
    rel_sig: float        # fused relative depth std
    rider: bool = False   # Scooter: a person box was merged as rider


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def merge_classes(raw, p, width=1440):
    """raw (n,6) COCO boxes -> list of (cls, score, box, coco_cls)."""
    raw = raw[raw[:, 4] >= p.min_score]
    persons = raw[raw[:, 5] == 0]
    objs = []
    for x1, y1, x2, y2, s, c in raw[np.argsort(-raw[:, 4])]:
        cls = COCO_TO_CLS.get(int(c))
        if int(c) == 7 and p.truck_as_car > 0:
            cls, s = CAR, s * p.truck_as_car
        if cls is None:
            continue
        box = [x1, y1, x2, y2]
        rider = False
        if cls == SCOOTER:
            # rider: a person overlapping the vehicle horizontally whose feet are inside the vehicle box
            for px1, py1, px2, py2, ps, _ in persons:
                ov = max(0.0, min(x2, px2) - max(x1, px1)) / max(1.0, min(x2 - x1, px2 - px1))
                if ov >= p.rider_overlap and y1 - 0.2 * (y2 - y1) <= py2 <= y2 + 0.05 * (y2 - y1) and py1 < y1:
                    box = [min(x1, px1), min(y1, py1), max(x2, px2), y2]
                    rider = True
                    break
        objs.append([cls, float(s), box, int(c), rider])
    # cross-class + duplicate suppression on the original (vehicle) boxes
    keep = []
    for o in objs:
        if all(_iou(o[2], k[2]) < p.nms_iou for k in keep):
            keep.append(o)
    return keep


def _undistort(calib, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, calib.K, calib.D)[:, 0]   # normalised image coordinates


def sample_depth(depth_map, box, full_hw=(928, 1440), excl=(), min_frac=0.2):
    """Median of the network depth in the central-lower part of the box; pixels inside `excl` boxes (nearer
    occluders) are left out, and nan is returned when less than `min_frac` of the window stays visible."""
    if depth_map is None:
        return np.nan
    sy, sx = depth_map.shape[0] / full_hw[0], depth_map.shape[1] / full_hw[1]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    r0, r1 = int((y1 + 0.3 * h) * sy), int(np.ceil((y2 - 0.1 * h) * sy))
    c0, c1 = int((x1 + 0.25 * w) * sx), int(np.ceil((x2 - 0.25 * w) * sx))
    r1, c1 = max(r1, r0 + 1), max(c1, c0 + 1)
    r0, c0 = max(r0, 0), max(c0, 0)
    patch = depth_map[r0:r1, c0:c1]
    if not patch.size:
        return np.nan
    if len(excl):
        keep = np.ones(patch.shape, bool)
        for ex1, ey1, ex2, ey2 in excl:
            a0, a1 = int(ey1 * sy) - r0, int(np.ceil(ey2 * sy)) - r0
            b0, b1 = int(ex1 * sx) - c0, int(np.ceil(ex2 * sx)) - c0
            keep[max(a0, 0):max(a1, 0), max(b0, 0):max(b1, 0)] = False
        if keep.mean() < min_frac:
            return np.nan
        patch = patch[keep]
    return float(np.median(patch))


def _occluders(objs, raw, p):
    """Per object, boxes of nearer objects (bottom edge lower by > occ_dy px) that overlap it."""
    others = [tuple(b[:4]) for b in raw if int(b[5]) in (0, 5, 7) and b[4] >= p.occ_other_score]
    boxes = [tuple(o[2]) for o in objs]
    out = []
    for i, b in enumerate(boxes):
        ex = []
        for j, o in enumerate(boxes + others):
            if j == i or o[3] <= b[3] + p.occ_dy:
                continue
            if min(b[2], o[2]) > max(b[0], o[0]) and min(b[3], o[3]) > max(b[1], o[1]):
                ex.append(o)
        out.append(ex)
    return out


def depth_cues(calib, cls, box, net_d, p, pro_d=np.nan):
    g = p.geom[cls]
    R, t = calib.T_cam_ego[:3, :3], calib.T_cam_ego[:3, 3]
    C = -R.T @ t
    x1, y1, x2, y2 = box
    uc = 0.5 * (x1 + x2)
    nb, nt = _undistort(calib, [[uc, y2], [uc, y1]])
    W, Hh = calib.width, calib.height
    bottom_cut = y2 >= Hh - p.border
    top_cut = y1 <= p.border
    side_cut = x1 <= p.border or x2 >= W - p.border
    cues = {}
    # ground plane
    zg = np.nan
    if 'ground' in p.use and not bottom_cut:
        ray = R.T @ np.array([nb[0], nb[1], 1.0])
        if ray[2] < -1e-4:
            tt = (-g.h_ground - C[2]) / ray[2]
            P = C + tt * ray
            hor = np.array([ray[0], ray[1], 0.0])
            hor /= np.linalg.norm(hor)
            Pc = R @ (P + g.off * hor) + t
            zg = float(Pc[2]) if Pc[2] > 0.5 else np.nan
    cues['ground'] = zg
    # height prior
    hn = nb[1] - nt[1]
    cues['height'] = float(g.H / hn) if ('height' in p.use and hn > 1e-4 and not bottom_cut
                                         and not top_cut) else np.nan
    # network
    cues['net'] = float(g.s_net * net_d + g.b_net) if ('net' in p.use and np.isfinite(net_d)) else np.nan
    if cls in p.pro_classes and g.sig_pro is not None:
        cues['pro'] = float(g.s_pro * pro_d + g.b_pro) if np.isfinite(pro_d) else np.nan
    if side_cut:
        cues['height'] = np.nan if cls == SCOOTER else cues['height']
    return cues


def _interp_extrap(z, xs, ys):
    """np.interp, but linear extrapolation with the last segment's slope beyond the last knot."""
    if z <= xs[-1]:
        return float(np.interp(z, xs, ys))
    slope = (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-6)
    return float(ys[-1] + max(slope, 0.0) * (z - xs[-1]))


def fuse(cues, cls, p):
    g = p.geom[cls]
    sig = dict(ground=g.sig_ground, height=g.sig_height, net=g.sig_net, pro=g.sig_pro)
    vals = [(k, v) for k, v in cues.items() if np.isfinite(v) and v > 0.5]
    if not vals:
        return np.nan, np.nan
    # iterate once: sigma depends on range
    z = float(np.exp(np.median([np.log(v) for _, v in vals])))
    interp = _interp_extrap if p.sig_extrap else np.interp
    for _ in range(2):
        w = np.array([1.0 / interp(z, *sig[k]) ** 2 for k, _ in vals])
        lz = np.array([np.log(v) for _, v in vals])
        z = float(np.exp((w * lz).sum() / w.sum()))
    return z, float(1.0 / np.sqrt(w.sum()))


class NetSelfCal:
    """Causal per-sequence estimate of the network-depth log-scale error, per class.

    Monocular metric depth has a scene-dependent scale error. The ground-plane cue is purely
    geometric (camera height + ray), so for confident detections whose box bottom is visible the
    residual log(z_ground / z_net) measures that error. The shrunk running median of past samples
    multiplies the net cue of later frames; samples of frame t only affect frames > t.
    """

    def __init__(self, p):
        self.p = p
        self.buf = {}

    def log_gain(self, cls, cue='net'):
        b = self.buf.get((cue, cls))
        if not b:
            return 0.0
        n = len(b)
        d = float(np.median(b)) * n / (n + self.p.selfcal_prior)
        return float(np.clip(d, -self.p.selfcal_max, self.p.selfcal_max))

    def update(self, samples):
        lo, hi = self.p.selfcal_z
        for cue, cls, score, zg, zn in samples:      # zg: reference cue, zn: corrected cue
            if score >= self.p.selfcal_min_score and np.isfinite(zg) and np.isfinite(zn) and lo <= zg <= hi and zn > 0.5:
                self.buf.setdefault((cue, cls), deque(maxlen=self.p.selfcal_window)).append(float(np.log(zg / zn)))


def lift_frame(raw, calib, depth_map, p, selfcal=None, pro_map=None):
    out = []
    samples = []
    R, t = calib.T_cam_ego[:3, :3], calib.T_cam_ego[:3, 3]
    objs = merge_classes(raw, p, calib.width)
    occ = _occluders(objs, raw[raw[:, 4] >= p.min_score], p) if p.occ_mask else [()] * len(objs)
    for (cls, score, box, coco, rider), excl in zip(objs, occ):
        if cls not in p.occ_cls.split(','):
            excl = ()
        net_d = sample_depth(depth_map, box, excl=excl, min_frac=p.occ_min_frac) if 'net' in p.use else np.nan
        pro_d = sample_depth(pro_map, box) if cls in p.pro_classes else np.nan
        cues = depth_cues(calib, cls, box, net_d, p, pro_d)
        if selfcal is not None and p.selfcal_ref == 'net':
            if 'ground' in cues and 'net' in cues:
                samples.append(('ground', cls, score, cues['net'], cues['ground']))
                cues['ground'] = cues['ground'] * np.exp(selfcal.log_gain(cls, 'ground'))
        elif selfcal is not None:
            for cue in ('net', 'pro'):
                if cue in cues:
                    samples.append((cue, cls, score, cues['ground'], cues[cue]))
                    cues[cue] = cues[cue] * np.exp(selfcal.log_gain(cls, cue))
        if coco == 7:
            cues['height'] = np.nan       # the car height prior does not hold for trucks
        if p.ground_gate_z > 0:
            zg_, zh_ = cues.get('ground', np.nan), cues.get('height', np.nan)
            if np.isfinite(zg_) and np.isfinite(zh_) and zg_ > p.ground_gate_z and abs(np.log(zg_ / zh_)) > p.ground_gate_tol:
                cues['ground'] = np.nan
        zc, rs = fuse(cues, cls, p)
        if not np.isfinite(zc):
            continue
        g = p.geom[cls]
        x1, y1, x2, y2 = box
        n = _undistort(calib, [[0.5 * (x1 + x2), y1 + g.kappa * (y2 - y1)]])[0]
        pc = np.array([n[0] * zc, n[1] * zc, zc])
        xyz = R.T @ (pc - t)
        out.append(Measurement(cls, score, tuple(map(float, box)), xyz, zc, cues, rs, rider))
    if selfcal is not None:
        selfcal.update(samples)        # used from the next frame on
    return out
