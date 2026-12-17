"""2D detections -> Car / Scooter measurements with a 3D centre in the current ego frame.

Steps per frame (uses only this frame's image-derived data and the fixed calibration):
1. class mapping: COCO car -> Car; motorcycle / bicycle -> Scooter. A person box that sits on a
   motorcycle is merged into it (rider + scooter is one object). Cross-class duplicates are removed.
2. three depth cues for the camera depth z_c of the object's 3D centre:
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
from dataclasses import dataclass, field, asdict, replace

import cv2
import numpy as np

from .contact import shared_variance
from .road_plane import rot_normal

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


def _capture_geom():
    """Same model fitted on Dev M02 against the GT centres moved to the image capture time
    (scripts/calibrate_lift.py --capture-time, new machine caches, 2026-12-11). Use with timing meas='camfr', where the
    measurement is placed with the ego pose at the capture time and the object state is filtered at that time: the
    frame-time constants above absorbed the M02 mean capture lag (~40 ms at ~11 m/s, ~0.4 m), which camfr removes."""
    return {
        CAR: ClassGeom(
            kappa=0.42, h_ground=1.77, off=2.1, H=1.609, s_net=0.6533, b_net=0.71,
            sig_ground=((8.1, 14.9, 25.9, 34.8, 43.0), (0.037, 0.042, 0.05, 0.113, 0.211)),
            sig_height=((8.1, 14.9, 25.9, 34.8, 43.0), (0.486, 0.051, 0.05, 0.086, 0.179)),
            sig_net=((8.1, 14.9, 25.9, 34.8, 43.0), (0.098, 0.02, 0.043, 0.158, 0.357))),
        SCOOTER: ClassGeom(
            kappa=0.447, h_ground=1.83, off=1.2, H=1.633, s_net=0.6089, b_net=-0.087,
            sig_ground=((7.6, 15.0, 26.2, 33.6, 45.9), (0.032, 0.051, 0.032, 0.074, 0.151)),
            sig_height=((7.6, 15.0, 26.2, 33.6, 45.9), (0.179, 0.046, 0.031, 0.024, 0.12)),
            sig_net=((7.6, 15.0, 26.2, 33.6, 45.9), (0.049, 0.032, 0.071, 0.061, 0.063))),
    }


def _capture_pos_geom():
    """Static camera (Track01): the capture-time POSITION constants (kappa, h_ground, off, H, s_net, b_net) with the
    frame-time cue error tables. The frame-time fit absorbed the Dev mean of v_rel * lag along the ray (GT relative
    velocity x capture lag, Dev M02: Car -0.14 m, Scooter -0.31 m, outputs/cache/t1_024_dev_lag_radial.py), i.e. it
    places objects nearer by that much; without ego motion that part is a pure bias. The error tables stay the
    frame-time ones: their capture-time refit changes the fusion weights (fit noise on 198 frames) and with it the
    activity decisions, which is a second, unrelated change (doc 07, section 4.4)."""
    fr, cp = _default_geom(), _capture_geom()
    pos = ('kappa', 'h_ground', 'off', 'H', 's_net', 'b_net')
    return {c: ClassGeom(**{**asdict(fr[c]), **{k: getattr(cp[c], k) for k in pos}}) for c in fr}


GEOM_SETS = {'frame': _default_geom, 'cap': _capture_geom, 'cappos': _capture_pos_geom}

# Network-cue constants of other depth caches (variant part depth=<tag>). Only s_net, b_net and sig_net depend on the
# depth model; the ground / height constants stay those of the geometry set. Fitted with scripts/calibrate_lift.py
# --depth <tag> ('frame') and --depth <tag> --capture-time ('cap', used by the capture-time / static-ego sets) on Dev M02,
# new machine, 2026-12-11.
#   moge2: MoGe-2 ViT-L (microsoft/moge-2-vitl, metric point map, horizontal FoV from the calibrated fx), cached by
#          scripts/cache_depth_new.py; see doc 07 section 7 for source commit, weights revision / SHA256 and licences.
NET_SETS = {
    # MetricAnything students. M02 calibration with the same box protocol as MoGe-2, 2026-12-14.
    'ma_depth': {
        'frame': {
            CAR: dict(s_net=0.8464, b_net=2.261, sig_net=((8.0, 15.0, 25.8, 35.0, 43.2), (0.083, 0.037, 0.027, 0.114, 0.292))),
            SCOOTER: dict(s_net=0.791, b_net=1.554, sig_net=((7.7, 14.7, 26.3, 34.2, 45.6), (0.064, 0.025, 0.021, 0.034, 0.064)))},
        'cap': {
            CAR: dict(s_net=0.8488, b_net=2.313, sig_net=((8.1, 14.9, 25.9, 34.8, 42.9), (0.117, 0.028, 0.03, 0.067, 0.273))),
            SCOOTER: dict(s_net=0.7933, b_net=1.882, sig_net=((7.6, 15.0, 26.2, 33.6, 45.9), (0.084, 0.023, 0.02, 0.032, 0.091)))},
    },
    'ma_point': {
        'frame': {
            CAR: dict(s_net=0.8385, b_net=2.728, sig_net=((8.0, 15.0, 25.8, 35.0, 43.2), (0.057, 0.043, 0.045, 0.17, 0.312))),
            SCOOTER: dict(s_net=0.78, b_net=2.215, sig_net=((7.7, 14.7, 26.3, 34.2, 45.6), (0.093, 0.027, 0.057, 0.034, 0.08)))},
        'cap': {
            CAR: dict(s_net=0.8306, b_net=2.969, sig_net=((8.1, 14.9, 25.9, 34.8, 42.9), (0.029, 0.045, 0.043, 0.128, 0.291))),
            SCOOTER: dict(s_net=0.7832, b_net=2.537, sig_net=((7.6, 15.0, 26.2, 33.6, 45.9), (0.088, 0.026, 0.052, 0.043, 0.085)))},
    },
    'moge2': {
        'frame': {
            CAR: dict(s_net=0.9216, b_net=1.739, sig_net=((8.0, 15.0, 25.8, 35.0, 43.2), (0.034, 0.028, 0.038, 0.123, 0.362))),
            SCOOTER: dict(s_net=0.908, b_net=0.615, sig_net=((7.7, 14.7, 26.3, 34.2, 45.6), (0.073, 0.037, 0.043, 0.063, 0.07)))},
        'cap': {
            CAR: dict(s_net=0.9217, b_net=1.838, sig_net=((8.1, 14.9, 25.9, 34.8, 42.9), (0.086, 0.03, 0.033, 0.1, 0.269))),
            SCOOTER: dict(s_net=0.9104, b_net=0.922, sig_net=((7.6, 15.0, 26.2, 33.6, 45.9), (0.027, 0.036, 0.035, 0.064, 0.083)))},
    },
}


def net_geom(geom, tag, timing, scooter_tag=''):
    """Copy of a geometry set with the network-cue constants of depth cache `tag` ('frame' or 'cap' fit)."""
    return {c: ClassGeom(**{**asdict(g), **NET_SETS[scooter_tag if c == SCOOTER and scooter_tag else tag][timing][c]})
            for c, g in geom.items()}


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
    # Track01: per-sequence cue-bias weighting. The cue error tables are fitted on Dev, where ridden scooters are seen from
    # behind; in a static scene a cue can leave its calibrated domain (S01 side-view scooters: height cue +6 % vs the
    # network / ground cues, which keep their Dev relation; S02: ground cue +24 %, road pitch). With cue_bias_n > 0 each
    # cue's residual against the mean of the other two (log depth; confident, unoccluded detections with all three cues,
    # past frames of this sequence only) is tracked per class; its shrunk median b = median * n / (n + cue_bias_n) is added
    # as variance, sig_eff^2 = sig^2 + b^2. Only the fusion weights change, never the cue values.
    cue_bias_n: int = 0
    cue_bias_window: int = 400    # most recent residuals per class and cue
    # Track01: road-plane normal (camera frame, pointing up) measured from road markings by mot.road_plane for this
    # static sequence. None keeps the ego-frame plane z = -h_ground. The camera height above the plane is unchanged.
    ground_n: tuple = None
    cue_bias_min_score: float = 0.5
    cue_bias_max_cover: float = 0.02  # skip a detection when another box covers more than this share of it
    cue_bias_z: tuple = (8.0, 35.0)   # fused-depth range of the samples (where the Dev error tables are well sampled)
    cue_bias_cls: str = 'Car,Scooter'  # classes it applies to; a car's box height is its rigid body height in any view,
                                       # a ridden scooter's depends on view and posture (Dev has rear views only)
    # samples are ridden scooters and cars only: the height prior is calibrated on ridden scooters (an unmerged rider
    # makes the box ~30 % shorter, Dev M02 rider=0: height cue +26 %), so unridden boxes would bias the estimate
    occ_mask: bool = False
    # Reporting-only occlusion mask (Track01): the measurement keeps the unmasked depth for association, activity and
    # the tracking filter; a second centre, fused with the network depth sampled without the pixels of nearer boxes
    # (occ_cls, occ_dy, occ_min_frac as occ_mask), goes to the reporting filter only. Dev M02: occ_mask on the full
    # pipeline raised the car LocA but lost 17 car TPs through the activity test (t1_24a).
    occ_report: bool = False
    semantic_depth: int = 0       # prefer road-user pixels inside the depth patch when they form a majority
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
    # Track01: ground-vs-net gate for cars without a height cue (side-cut boxes, lift.cut_car_wh). With only ground and
    # net left, a road pitch error moves the ground cue far (S02 ground/height +22 %, car #8 entering the right edge:
    # ground 40-43 m, net 25 m, full-view lane later at ~26 m), and the fused depth lands between the two. With
    # ground_gate_net > 0 the ground cue is dropped when log(ground / net) exceeds it; one-sided because pitch and
    # near-horizon errors push the ground cue far. Current-frame cues only.
    ground_gate_net: float = 0.0
    occ_cls: str = 'Car'          # classes (comma list) that use the mask: a thin scooter box minus its occluder is
                                  # mostly background, so masking pushes scooters far (Dev: net +0.8 log)
    # Track02: leave-one-out consensus of the three depth cues. The cue error tables are fitted on Dev inliers only
    # (pairs where the cues roughly agree), so a cue that fails outright (net cue reading a nearer occluder, ground cue on
    # a road slope far away, height cue on a tall van) is outside the model and still pulls the weighted log-mean. With
    # consensus_k > 0 and >= 3 cues, each cue is compared with the fusion of the others; the worst one is dropped when its
    # normalised residual |log z_k - m_-k| / sqrt(sig_k^2 + var_-k) exceeds consensus_k (a 3-sigma test, no Dev tuning).
    consensus_k: float = 0.0
    # Track02: physical error model of the ground cue beyond the calibrated range. The ground depth is h / tan(theta),
    # theta = depression of the box-bottom ray, so a road pitch / slope error d_theta gives dz / z = z d_theta / h: a
    # constant inverse-depth error, i.e. a relative error that grows linearly with the depth the cue itself reads
    # (Test M01: a parked car's ground cue reads 98-166 m while its height and net cues agree on 40-50 m; with the
    # clamped Dev table the fused depth sits at 67-78 m, then collapses after the car enters the activation range and
    # the KF learns 20 m/s). With ground_sig_own the ground cue's relative std is max(table(z), s_last * z_ground /
    # z_last) once its own reading z_ground exceeds the last knot z_last (s_last = table value there); inside the Dev
    # range nothing changes, and no new constant is fitted.
    ground_sig_own: bool = False
    ground_sig_own_cls: str = 'Car,Scooter'   # classes ground_sig_own applies to (comma list)
    # Track01: Car height cue on side-cut boxes. A car entering the image from the side shows its front / rear corner
    # first; the hood or boot is lower than the roof, so the box height is too small and H / h reads too far until the
    # roof is inside the image (Test S01 / S02, side-cut Car boxes at 8-45 m: height cue vs network cue +0.70 log at
    # w/h < 0.3, +0.35 at 0.3-0.5, like uncut boxes from ~0.7; Dev M02 has 4 side-cut Car boxes). The far birth depth
    # then becomes a false approaching velocity in the KF. With cut_car_wh > 0, a Car box cut by the left / right border
    # whose w/h is below cut_car_wh drops its height cue, as side-cut Scooter boxes always do.
    cut_car_wh: float = 0.0
    # Track01: smooth (Huber) cue fusion. A single cue can fail outright on one frame (net cue reading an occluder or a
    # background patch: Test S02 scooter net 12.3 m vs ground 37.4 / height 28.9 m; a bottom-occluded box), and the
    # weighted log-mean follows it by 5-10 m. consensus_k drops the worst cue with a hard per-frame test, so the fused
    # depth steps whenever the dropped cue alternates between frames. With huber_c > 0 and >= 3 cues, each cue's weight
    # is multiplied by min(1, huber_c / r_k), r_k its normalised leave-one-out residual (as in consensus_k), iterated
    # with the cue sigmas re-evaluated at the current fused depth (IRLS); the fused std is 1 / sqrt(sum w h), so a
    # disagreeing detection also carries a larger covariance into the tracker. Continuous in the cue values.
    huber_c: float = 0.0
    # Historical overlap suppression. Some light trucks and vans are valid Car targets.
    # YOLO sometimes puts a car box on the same vehicle (Test S02 minibus:
    # bus 0.74 + car 0.63 on one box, output as Car). With bus_truck_iou > 0 a COCO car box is dropped when a bus / truck
    # box with score >= 0.3 and >= the car's own score overlaps it with IoU >= bus_truck_iou (when YOLO prefers 'car',
    # e.g. a van-like cab at car 0.59 / truck 0.47, the car box stays).
    bus_truck_iou: float = 0.0
    commercial: int = 0  # require geometry and semantic evidence for light/box trucks
    # Inflate only the reporting filter's ray variance when depth cues are mutually inconsistent.
    report_scatter: int = 0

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
    ray_var_scale: float = 1.0
    contact: dict = None
    net_weight: float = 0.0  # fractional contribution to fused log depth
    xyz_report: np.ndarray = None  # LiftParams.occ_report: centre for the reporting filter (None = xyz)
    ground_weight: float = 0.0
    shares: dict = None   # fractional weight of each cue in the fused log depth (diagnostics)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def merge_classes(raw, p, width=1440, *, commercial=None):
    """raw (n,6) COCO boxes -> list of (cls, score, box, coco_cls)."""
    raw = raw[raw[:, 4] >= p.min_score]
    if p.bus_truck_iou > 0 and len(raw):
        kinds = (5,) if commercial is not None else (5, 7)
        big = raw[np.isin(raw[:, 5], kinds) & (raw[:, 4] >= 0.3)]
        if len(big):
            drop = [i for i, row in enumerate(raw) if int(row[5]) == 2 and any(
                _iou(row[:4], b[:4]) >= p.bus_truck_iou and b[4] >= row[4] for b in big)]
            raw = np.delete(raw, drop, axis=0)
    persons = raw[raw[:, 5] == 0]
    objs = []
    for x1, y1, x2, y2, s, c in raw[np.argsort(-raw[:, 4])]:
        cls = COCO_TO_CLS.get(int(c))
        if int(c) == 7:
            weight = p.truck_as_car if commercial is None else commercial.get((x1, y1, x2, y2), 0.)
            if weight > 0:
                cls, s = CAR, s * weight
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
    if commercial is not None:
        objs.sort(key=lambda o: -o[1])
    keep = []
    for o in objs:
        if all(_iou(o[2], k[2]) < p.nms_iou for k in keep):
            keep.append(o)
    return keep


def _undistort(calib, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, calib.K, calib.D)[:, 0]   # normalised image coordinates


def sample_depth(depth_map, box, full_hw=(928, 1440), excl=(), min_frac=0.2, labels=None):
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
    foreground = None
    if labels is not None:
        region = labels[r0:r1, c0:c1]
        foreground = (region >= 11) & (region <= 18)
    if len(excl):
        keep = np.ones(patch.shape, bool)
        for ex1, ey1, ex2, ey2 in excl:
            a0, a1 = int(ey1 * sy) - r0, int(np.ceil(ey2 * sy)) - r0
            b0, b1 = int(ex1 * sx) - c0, int(np.ceil(ex2 * sx)) - c0
            keep[max(a0, 0):max(a1, 0), max(b0, 0):max(b1, 0)] = False
        if keep.mean() < min_frac:
            return np.nan
        patch = patch[keep]
        if foreground is not None:
            foreground = foreground[keep]
    if foreground is not None and foreground.mean() >= .5:
        patch = patch[foreground]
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


def _ground_cam(n, d, nb, off):
    """Ground cue with a plane given in the camera frame: n . X = -d (n unit, pointing up, d = camera height)."""
    r = np.array([nb[0], nb[1], 1.0])
    s = float(n @ r)
    if s > -1e-4:
        return np.nan
    P = (-d / s) * r
    hor = r - s * n
    hor /= np.linalg.norm(hor)
    z = float((P + off * hor)[2])
    return z if z > 0.5 else np.nan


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
        if p.ground_n is not None:
            zg = _ground_cam(np.asarray(p.ground_n, float), g.h_ground + C[2], nb, g.off)
        elif ray[2] < -1e-4:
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
        if cls == CAR and p.cut_car_wh > 0 and (x2 - x1) < p.cut_car_wh * (y2 - y1):
            cues['height'] = np.nan
    return cues


def _interp_extrap(z, xs, ys):
    """np.interp, but linear extrapolation with the last segment's slope beyond the last knot."""
    if z <= xs[-1]:
        return float(np.interp(z, xs, ys))
    slope = (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-6)
    return float(ys[-1] + max(slope, 0.0) * (z - xs[-1]))


def fuse(cues, cls, p, extra=None):
    return _fusion(cues, cls, p, extra)[:2]


def _fusion(cues, cls, p, extra=None, *, shares=None):
    """Return depth, relative sigma and a variance multiplier for the reporting filter."""
    vals = [(k, v) for k, v in cues.items() if np.isfinite(v) and v > 0.5]
    if not vals:
        return np.nan, np.nan, 1.0
    z, w, lz = _fuse_vals(vals, cls, p, extra, p.huber_c if len(vals) >= 3 else 0.0)
    if p.consensus_k > 0 and len(vals) >= 3:
        r = np.zeros(len(vals))
        for k in range(len(vals)):
            o = np.arange(len(vals)) != k
            m_o = (w[o] * lz[o]).sum() / w[o].sum()
            r[k] = abs(lz[k] - m_o) / np.sqrt(1.0 / w[k] + 1.0 / w[o].sum())
        k = int(np.argmax(r))
        if r[k] > p.consensus_k:
            vals.pop(k)
            z, w, lz = _fuse_vals(vals, cls, p, extra)
    if shares is not None:
        shares.update((k, float(f)) for (k, _), f in zip(vals, w / w.sum()))
    scale = 1.0
    if p.report_scatter and len(w) > 1:
        # One fitted parameter (log depth). With consistent independent cues, Q is approximately
        # chi-squared with n-1 degrees of freedom. Above its 99th percentile use the observed
        # reduced chi-square instead of trusting the nominal variance of incompatible cues.
        dof = len(w) - 1
        q = float(w @ np.square(lz - np.log(z)))
        if q > (0.0, 6.635, 9.210, 11.345)[dof]:
            scale = q / dof
    return z, float(1.0 / np.sqrt(w.sum())), scale


def _loo_resid(w, lz, h):
    """Normalised leave-one-out residual of each cue against the (h-weighted) log-mean of the others."""
    n = len(lz)
    r = np.zeros(n)
    for k in range(n):
        o = np.arange(n) != k
        wo = (w[o] * h[o]).sum()
        r[k] = abs(lz[k] - (w[o] * h[o] * lz[o]).sum() / wo) / np.sqrt(1.0 / w[k] + 1.0 / wo)
    return r


def _fuse_vals(vals, cls, p, extra=None, huber_c=0.0):
    g = p.geom[cls]
    sig = dict(ground=g.sig_ground, height=g.sig_height, net=g.sig_net, pro=g.sig_pro)
    # iterate once: sigma depends on range
    z = float(np.exp(np.median([np.log(v) for _, v in vals])))
    interp = _interp_extrap if p.sig_extrap else np.interp
    ex = extra or {}
    def sd(k, v, z):
        s_ = interp(z, *sig[k])
        if k == 'ground' and p.ground_sig_own and v > sig[k][0][-1] and cls in p.ground_sig_own_cls.split(','):
            s_ = max(s_, sig[k][1][-1] * v / sig[k][0][-1])
        return s_

    lz = np.array([np.log(v) for _, v in vals])
    h = np.ones(len(vals))
    # huber_c > 0 (LiftParams.huber_c): IRLS, each weight times min(1, c / r_k), sigmas re-evaluated at the current z
    for _ in range(6 if huber_c > 0 else 2):
        w = np.array([1.0 / (sd(k, v, z) ** 2 + ex.get(k, 0.0)) for k, v in vals])
        if huber_c > 0:
            h = np.minimum(1.0, huber_c / np.maximum(_loo_resid(w, lz, h), 1e-9))
        z = float(np.exp((w * h * lz).sum() / (w * h).sum()))
    return z, w * h, lz


class CueBias:
    """Causal per-sequence bias of each depth cue against the other two (LiftParams.cue_bias_n); see LiftParams.

    var(cls) gives the extra variance per cue for the fusion; update() takes the samples of the current frame, so they
    only affect later frames."""
    CUES = ('ground', 'height', 'net')

    def __init__(self, p):
        self.p = p
        self.buf = {}

    def var(self, cls):
        out = {}
        if cls not in self.p.cue_bias_cls.split(','):
            return out
        for c in self.CUES:
            b = self.buf.get((cls, c))
            if b:
                n = len(b)
                out[c] = (float(np.median(b)) * n / (n + self.p.cue_bias_n)) ** 2
        return out

    def update(self, samples):
        for cls, cues in samples:
            lz = {c: np.log(cues[c]) for c in self.CUES}
            for c in self.CUES:
                o = [lz[k] for k in self.CUES if k != c]
                self.buf.setdefault((cls, c), deque(maxlen=self.p.cue_bias_window)).append(float(lz[c] - np.mean(o)))


def _cover(box, boxes):
    """Largest share of `box` covered by another box of the list."""
    x1, y1, x2, y2 = box
    a = max((x2 - x1) * (y2 - y1), 1e-6)
    best = 0.0
    for o in boxes:
        if o is box:
            continue
        iw, ih = min(x2, o[2]) - max(x1, o[0]), min(y2, o[3]) - max(y1, o[1])
        if iw > 0 and ih > 0:
            best = max(best, iw * ih / a)
    return best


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


def contact_cues(calib, cls, box, p, evidence, mode, net_d, pro_d, extra):
    """Keep the image box for association and sampling. Only geometry uses the predicted bottom."""
    x1, y1, x2, y2 = map(float, box)
    adjusted = (x1, y1, x2, y2 + evidence.shift_px)
    if evidence.pitch_deg and p.ground_n is not None:
        p = replace(p, ground_n=rot_normal(p.ground_n, evidence.pitch_deg, 0.))
    cues = depth_cues(calib, cls, adjusted, net_d, p, pro_d)
    added = {}
    if evidence.sigma_px > 0:
        probe = depth_cues(calib, cls, (*adjusted[:3], adjusted[3]-1.), net_d, p, pro_d)
        keys = ('ground',) if mode == 'ground' else ('ground', 'height')
        jac = {k: np.log(probe[k] / cues[k]) for k in keys
               if min(probe[k], cues[k]) > .5 and np.isfinite(probe[k] + cues[k])}
        added = shared_variance(jac, evidence.sigma_px)
        for key, var in added.items():
            extra[key] = extra.get(key, 0.) + var
    # Contact point in ego coordinates, before the class-specific centre offset.
    R, t = calib.T_cam_ego[:3, :3], calib.T_cam_ego[:3, 3]
    n = np.asarray(p.ground_n) if p.ground_n is not None else R[:, 2]
    u, v = .5*(x1+x2), adjusted[3]
    ray = np.r_[_undistort(calib, [[u, v]])[0], 1.]
    d = p.geom[cls].h_ground - (R.T @ t)[2]
    xyz = R.T @ (-d / (n @ ray) * ray - t) if n @ ray < -1e-4 else [np.nan]*3
    diag = dict(vars(evidence), u=u, v=v, gx=xyz[0], gy=xyz[1], gz=xyz[2],
                var_ground=added.get('ground', 0.), var_height=added.get('height', 0.))
    return cues, adjusted, diag


def commercial_boxes(raw, calib, depth, labels, p):
    """Use current-frame evidence only. Do not assign a sedan height to a cargo box."""
    if depth is None or labels is None:
        raise ValueError('Commercial classification needs metric depth and semantic labels')
    weights = {}
    scale = np.array([labels.shape[1]/calib.width, labels.shape[0]/calib.height])
    for l, t, r, b, s, kind in raw:
        if kind != 7 or s < .25 or b >= calib.height-p.border or t <= p.border:
            continue
        box = (l, t, r, b)
        # A bus or an already measured passenger vehicle must not generate a second detection.
        if any(k in (2, 5) and score >= .5 and _iou(box, (x, y, u, v)) >= .5
               for x, y, u, v, score, k in raw):
            continue
        a, y, u, v = np.rint(np.array(box)*np.tile(scale, 2)).astype(int)
        inside = labels[max(0, y):v, max(0, a):u]
        if not inside.size or np.mean(inside == 15) > .25 or np.mean(np.isin(inside, [13, 14])) < .4:
            continue
        z = depth_cues(calib, CAR, box, sample_depth(depth, box), p)
        zg, zn = z['ground'], z['net']
        if not (1 < zg < 90 and 1 < zn < 90 and .7 < zg/zn < 1.4):
            continue
        mid = .5*(l+r)
        bot, top = _undistort(calib, [[mid, b], [mid, t]])
        height = (bot[1]-top[1])*np.sqrt(zg*zn)
        if not 1.35 <= height <= 3.85:
            continue
        # A cropped truck may sustain an existing confirmed track, never start one.
        clipped = l <= p.border or r >= calib.width-p.border
        weights[box] = .49 if clipped else .8
    return weights


def lift_frame(raw, calib, depth_map, p, selfcal=None, pro_map=None, cuebias=None, labels=None,
               instance_sample=None, scooter_map=None, contact=None, surface=None):
    out = []
    samples = []
    cb_samples = []
    R, t = calib.T_cam_ego[:3, :3], calib.T_cam_ego[:3, 3]
    commercial = commercial_boxes(raw, calib, depth_map, labels, p) if p.commercial else None
    objs = merge_classes(raw, p, calib.width, commercial=commercial)
    evidence = contact.observe(objs, raw, calib, p.border) if contact is not None else [None] * len(objs)
    object_depth = instance_sample(objs) if instance_sample is not None else {}
    foreground = labels if p.semantic_depth else None
    if p.semantic_depth:
        if depth_map is None or labels is None:
            raise ValueError('semantic_depth requires both depth and labels')
        if labels.shape != depth_map.shape:
            foreground = cv2.resize(labels, depth_map.shape[::-1], interpolation=cv2.INTER_NEAREST)
    occ = _occluders(objs, raw[raw[:, 4] >= p.min_score], p) if p.occ_mask else [()] * len(objs)
    occ_r = _occluders(objs, raw[raw[:, 4] >= p.min_score], p) if p.occ_report and not p.occ_mask else [()] * len(objs)
    for index, ((cls, score, box, coco, rider), excl) in enumerate(zip(objs, occ)):
        if cls not in p.occ_cls.split(','):
            excl = ()
        # A rejected or missing instance mask must fall back to the same model as its calibration.
        source = scooter_map if cls == SCOOTER and scooter_map is not None else depth_map
        net_d = np.nan
        if index in object_depth:
            net_d = object_depth[index]
        elif 'net' in p.use:
            net_d = sample_depth(source, box, excl=excl, min_frac=p.occ_min_frac, labels=foreground)
        pro_d = sample_depth(pro_map, box) if cls in p.pro_classes else np.nan
        extra = cuebias.var(cls) if cuebias is not None else {}
        geom_box, diag = box, None
        if evidence[index] is not None:
            cues, geom_box, diag = contact_cues(calib, cls, box, p, evidence[index], contact.mode, net_d, pro_d, extra)
        else:
            cues = depth_cues(calib, cls, box, net_d, p, pro_d)
        def finish(cues, record):
            # selfcal gains (samples recorded once, for the association depth), truck rule and ground gates
            if selfcal is not None and p.selfcal_ref == 'net':
                if 'ground' in cues and 'net' in cues:
                    if record:
                        samples.append(('ground', cls, score, cues['net'], cues['ground']))
                    cues['ground'] = cues['ground'] * np.exp(selfcal.log_gain(cls, 'ground'))
            elif selfcal is not None:
                for cue in ('net', 'pro'):
                    if cue in cues:
                        if record:
                            samples.append((cue, cls, score, cues['ground'], cues[cue]))
                        cues[cue] = cues[cue] * np.exp(selfcal.log_gain(cls, cue))
            if coco == 7:
                cues['height'] = np.nan       # the car height prior does not hold for trucks
            if p.ground_gate_z > 0:
                zg_, zh_ = cues.get('ground', np.nan), cues.get('height', np.nan)
                if np.isfinite(zg_) and np.isfinite(zh_) and zg_ > p.ground_gate_z and abs(np.log(zg_ / zh_)) > p.ground_gate_tol:
                    cues['ground'] = np.nan
            if p.ground_gate_net > 0 and cls == CAR and not np.isfinite(cues.get('height', np.nan)):
                zg_, zn_ = cues.get('ground', np.nan), cues.get('net', np.nan)
                if np.isfinite(zg_) and np.isfinite(zn_) and zn_ > 0 and np.log(zg_ / zn_) > p.ground_gate_net:
                    cues['ground'] = np.nan
            return cues
        cues = finish(cues, True)
        shares = {}
        zc, rs, scale = _fusion(cues, cls, p, extra, shares=shares)
        if cuebias is not None and score >= p.cue_bias_min_score and (cls == CAR or rider) \
                and cls in p.cue_bias_cls.split(',') \
                and p.cue_bias_z[0] <= zc <= p.cue_bias_z[1] \
                and all(np.isfinite(cues.get(c, np.nan)) and cues.get(c, 0) > 0.5 for c in CueBias.CUES) \
                and _cover(box, [o[2] for o in objs]) <= p.cue_bias_max_cover:
            cb_samples.append((cls, {c: cues[c] for c in CueBias.CUES}))
        if not np.isfinite(zc):
            continue
        g = p.geom[cls]
        x1, y1, x2, y2 = geom_box
        n = _undistort(calib, [[0.5 * (x1 + x2), y1 + g.kappa * (y2 - y1)]])[0]
        pc = np.array([n[0] * zc, n[1] * zc, zc])
        xyz = R.T @ (pc - t)
        xyz_report = None
        if (occ_r[index] and cls in p.occ_cls.split(',') and 'net' in p.use and index not in object_depth):
            net_r = sample_depth(source, box, excl=occ_r[index], min_frac=p.occ_min_frac, labels=foreground)
            if evidence[index] is not None:
                cues_r, box_r, _ = contact_cues(calib, cls, box, p, evidence[index], contact.mode, net_r, pro_d, extra)
            else:
                cues_r, box_r = depth_cues(calib, cls, box, net_r, p, pro_d), box
            zc_r = _fusion(finish(cues_r, False), cls, p, extra)[0]
            if np.isfinite(zc_r):
                a1, b1, a2, b2 = box_r
                n_r = _undistort(calib, [[0.5 * (a1 + a2), b1 + g.kappa * (b2 - b1)]])[0]
                xyz_report = R.T @ (np.array([n_r[0] * zc_r, n_r[1] * zc_r, zc_r]) - t)
        if surface is not None and np.isfinite(cues.get('ground', np.nan)):
            delta = surface.delta(box, g.h_ground, p.border, cues)
            if abs(delta) > 1e-6:
                revised = dict(cues, ground=cues['ground'] + delta)
                noise = extra
                if surface.mode == 'uncertainty':
                    # Impose a floor, avoiding double counting the empirical variance.
                    prior = np.interp(zc, *g.sig_ground)**2
                    noise = dict(extra, ground=max(extra.get('ground', 0.), surface.variance(zc)-prior))
                depth = _fusion(revised, cls, p, noise)[0]
                if np.isfinite(depth):
                    xyz_report = R.T @ (pc * (depth / zc) - t)
        out.append(Measurement(cls, score, tuple(map(float, box)), xyz, zc, cues, rs, rider, scale, diag,
                               shares.get('net', 0.), xyz_report, shares.get('ground', 0.), dict(shares)))
    if selfcal is not None:
        selfcal.update(samples)        # used from the next frame on
    if cuebias is not None:
        cuebias.update(cb_samples)     # used from the next frame on
    return out
