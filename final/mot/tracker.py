"""Strictly online 3D multi-object tracker in the world frame.

Per frame (nothing from the future is ever read; outputs are final once returned):
1. predict every track with a constant-velocity Kalman filter to the current timestamp;
2. lift detections to the world frame with the current ego pose; each detection carries an
   anisotropic, range-dependent covariance (monocular depth error lies along the camera ray);
3. association (Hungarian), two stages (high-score detections first, then low-score ones to the
   remaining confirmed tracks). Two cost modes:
   - 'maha' : cost = Mahalanobis d^2 + ln|S| with a chi-square gate (pure 3D);
   - 'iou'  : the predicted 3D centre is projected into the current image and the track's last box is
     moved / rescaled with it (ego motion and object motion compensated); cost = 1 - IoU(predicted box,
     detection box), with a loose 3D Mahalanobis gate. Neighbouring parked vehicles ~1 m apart are
     separated cleanly in the image although their 3D estimates overlap. Detections / tracks left
     over are then associated with the 3D cost (handles long occlusions where the box prediction drifts);
4. track life cycle: tentative -> confirmed after `min_hits`, deleted after `max_age` misses;
5. activity gate: a track is output only once its world-frame speed is significantly above
   `v_active` (parked vehicles are not scored GT, so outputting them costs FP). The flag latches,
   so a vehicle that later stops (still TRACK / IGNORE in GT) keeps its ID;
6. output: confirmed + active tracks, converted back to the current ego frame. ID and class are
   fixed at the first output and never revised.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import inv_T, transform

CHI2_3_999 = 16.27   # 3-dof, 99.9 %
CHI2_2_99 = 9.21     # 2-dof, 99 %


def _assign_with_unmatched(cost, u):
    """Minimum-cost assignment where every row / column may stay unmatched at cost u (augmented square matrix).
    A pair (cost c) is taken only if it beats leaving both unmatched (c < 2u), and two mediocre pairs are not
    preferred over one good pair just to match more items."""
    n, m = cost.shape
    big = 1e12
    A = np.full((n + m, m + n), big)
    A[:n, :m] = np.where(np.isfinite(cost), cost, big)
    A[np.arange(n), m + np.arange(n)] = u
    A[n + np.arange(m), np.arange(m)] = u
    A[n:, m:] = 0.0
    r, k = linear_sum_assignment(A)
    return [(i, j) for i, j in zip(r, k) if i < n and j < m and np.isfinite(cost[i, j])]


@dataclass
class TrackerConfig:
    cam_pos_ego: tuple = (1.0, 0.0, -0.2)     # only for the fallback covariance (synthetic tests)
    # fallback measurement std (m) = a + b * range, along ray / lateral / vertical
    sig_ray: tuple = (0.3, 0.05)
    sig_lat: tuple = (0.15, 0.005)
    sig_up: tuple = (0.15, 0.005)
    q_acc: dict = field(default_factory=lambda: dict(Car=3.0, Scooter=3.0))  # m/s^2 white accel
    q_z: float = 0.3                         # m/sqrt(s) random walk on height
    sig_v0: float = 8.0                      # initial velocity std (m/s)
    gate: float = CHI2_3_999
    class_penalty: float = 4.0
    high_score: float = 0.5
    low_score: float = 0.2
    min_hits: int = 3
    max_age: int = 15                        # frames without update before deletion (confirmed)
    tentative_max_age: int = 1
    coast_output: int = 0                    # output predicted position for up to N missed frames
    activity_gate: bool = True
    v_active: float = 1.0                    # m/s
    activity_chi2: float = CHI2_2_99
    activity: str = 'kf'                     # 'kf' (velocity chi2 on the filter) | 'lrt' (static vs CV fit)
    lrt_window: int = 10                     # measurements kept for the static test (~1 s)
    lrt_min_n: int = 5
    lrt_chi2: float = 13.82                  # chi2(2 dof, 99.9 %) for static-vs-moving likelihood ratio
    lrt_huber: float = 3.0                   # per-measurement Mahalanobis residual cap (robust to outliers)
    lrt_scale_sigma: float = 0.15            # prior std of the per-object monocular depth scale (0 = no scale term)
    rider_mode: str = 'off'                  # Scooter activity from the rider cue: 'off' | 'require' | 'suffice'
    rider_min_ratio: float = 0.5             # share of associated detections with a merged rider
    rider_window: int = 0                    # >0: the share is taken over the last N associated detections only
                                             # (a waiting rider is often missed; lifetime counts delay the start)
    rider_chi2: float = 0.0                  # >0: velocity chi2 threshold for scooters with a rider (relaxed)
    rider_v_active: float = 0.0              # >0: speed threshold for scooters with a rider
    lane_mode: str = 'off'                   # stopped-in-traffic cue: 'off' | 'corridor' | 'flow'
    lane_corridor: float = 5.2               # corridor: |lateral offset from the ego heading line| (m)
    lane_dist: float = 1.2                   # flow: max distance to a traffic-flow line (m)
    lane_ext: float = 40.0                   # flow: extension of a flow line along its direction (m)
    lane_min_hits: int = 5                   # evidence before a stationary in-lane track is output
    flow_min_speed: float = 2.0              # tracks faster than this (and active) define flow lines
    max_out_range: float = 0.0               # >0: do not output tracks farther than this (m, ego frame)
    assoc: str = 'maha'                      # 'maha' | 'iou'
    iou_min: float = 0.1
    iou_gate: float = 50.0                   # loose 3D Mahalanobis gate in 'iou' mode
    iou_class_penalty: float = 0.3
    # cost of leaving one track or one detection unmatched (0 = legacy: invalid pairs get a large finite cost, so
    # the assignment maximises the number of pairs and can swap two ids to avoid leaving an occluded track unmatched)
    unmatched_iou: float = 0.0
    unmatched_maha: float = 0.0
    # apparent radial motion of parked objects seen from a moving ego: a range-dependent monocular depth bias b(z)
    # makes a still object drift along the line of sight at about (b + z b'(z)) * (ego closing speed). The KF
    # activity test discounts kappa * |ego velocity . line of sight| from the radial velocity (0 = off).
    ego_radial_kappa: float = 0.0
    # evaluate the (sticky) activity test only within this ego range (m, 0 = everywhere): beyond the output range the
    # monocular depth noise makes the filtered velocity unreliable, and a far-away false activation of a parked car
    # would stay set when it comes into the output range
    act_max_range: float = 0.0
    # static-camera image-motion activity cue (only frames whose ego pose matches the current one)
    img_mode: str = 'off'                    # comma list of: 'suffice' (image motion activates), 'veto' (image-static
                                             # blocks the KF test), 'hold' (no output while image-static and never seen
                                             # moving in the image); 'both' = suffice,veto
    img_move_n: int = 10                     # most recent samples for the moving test (~1 s)
    img_static_n: int = 30                   # most recent samples for the static veto (~3 s)
    img_min_n: int = 6
    img_pose_tol: tuple = (0.15, 0.005)      # ego translation (m) / rotation (rad) tolerance to the current pose
    img_chi2: float = 10.83                  # chi2(1 dof, 99.9 %) on the lateral image-derived velocity
    img_veto_k: float = 2.0                  # veto when |v| + k * se < v_active on both axes
    img_px_floor: tuple = (1.0, 1.5)         # per-sample noise floor (px) of the box centre column / box height
    # static camera, ego waiting: a still Scooter with a rider, standing on the road and seen side-on (box w/h above
    # the side/front midpoint: side view ~1.1, front/back view ~0.45) belongs to cross traffic, whose light changes
    # while the ego waits -> stopped for traffic, output it (and exempt it from 'hold'). Front/back-on still riders
    # share the ego's phase (or are parked) and stay held. Needs the image-motion cue and a semantic cache.
    xwait: bool = False
    xwait_aspect: float = 0.8
    xwait_road: float = 0.5
    xwait_min_meas: int = 10
    img_occ_max: float = 1.0                 # moving test only on samples whose box overlaps other detections by at
                                             # most this share of its own area (1.0 = no occlusion guard)
    # Track01 (static camera), img_mode 'fast': a vehicle crossing at 25 m and 5 m/s moves ~20 px per frame, far above
    # the 1-2 px box jitter, while the KF test needs ~5 frames (its lateral noise also covers moving-ego pose errors).
    # The last img_fast_n same-view samples must show BOTH box edges (none at the image border) moving the same way,
    # step by step (no reversal beyond 2 px, every step >= 1/4 of the fastest one, so a single jump of the box to a
    # neighbouring vehicle does not count), each by >= img_fast_px, at similar rates (ratio 0.5-2) and at >= v_active
    # at the camera depth of the box. Partial occlusion / truncation move one edge only. The verdict counts like the KF
    # test: a Scooter still needs its rider (rider_mode), and the track is latched active ('imgfast').
    img_fast_n: int = 4
    img_fast_px: float = 8.0
    # Track01 (static camera), img_mode 'fast': border entry. A box touching the left (right) image border in all of its
    # last img_border_n same-view samples is truncated, so the two-edge test above skips it, and the KF test waits for
    # the depth to settle (a vehicle entering from the side activates 4-5 frames late). Here its inner edge alone must
    # move away from the border step by step (no step back beyond 2 px, every step >= 1/4 of the fastest), by
    # >= img_fast_px in total and at >= v_active at the box's camera depth. The verdict counts like the fast test
    # (a Scooter still needs its rider). 0 = off.
    img_border_n: int = 0
    # Track01 (static camera): short-gap coasting. The GT keeps an active vehicle as TRACK through gaps of <= 5 frames
    # between reliably localised frames; scooters crossing in groups lose their detection for 1-5 frames (occlusion by
    # neighbours, detector misses). With coast_static = N > 0 a track that was output at its last measured frame keeps
    # being output at its predicted position for up to N missed frames, only while the camera has not moved since its
    # last box (same-view test) and the predicted box stays inside the image by coast_margin px (a vehicle leaving the
    # view is not extrapolated out of it).
    coast_static: int = 0
    coast_margin: float = 10.0
    # heading-aware centre offset: the lift places the centre `off_end` behind the visible surface (calibrated on
    # Dev, vehicles seen end-on); seen from the side the centre is only half a vehicle width behind it.
    heading_offset: bool = False
    off_end: dict = field(default_factory=lambda: dict(Car=1.8, Scooter=1.0))
    half_width: dict = field(default_factory=lambda: dict(Car=0.9, Scooter=0.35))
    heading_min_speed: float = 2.0           # m/s; the heading comes from the filtered velocity
    # Track02 (moving ego): robust confirmation of the KF activity test. A single outlier measurement (an association
    # jump along the camera ray, a class switch of a young track) makes the KF velocity spike far above v_active and
    # the sticky flag latches on a parked vehicle. With robust_act_n > 0 the test also needs the Theil-Sen world
    # velocity of the last robust_act_n measurements (component-wise median of pairwise slopes) to reach v_active.
    robust_act_n: int = 0
    robust_act_min_n: int = 5
    robust_act_min_dt: float = 0.15          # s, ignore measurement pairs closer in time (noise amplification)
    robust_act_z: float = 0.0                # >0: also need |v| / se >= z, se from the residual MAD of the robust fit
    robust_act_veto: float = 0.0             # >0: veto mode instead: block the KF test only while the window is
                                             # confidently still, |v| + k * se < v_active (k = this value)
    # Track02: a tentative track (hits < min_hits) may not take a detection of the other class. Observed: a Scooter
    # track born on a near scooter takes, one frame later, an overlapping Car box 12-20 m further along the same ray;
    # the jump becomes a 15-25 m/s velocity and the activity flag latches on a parked car.
    tent_same_class: bool = False
    # Track02: no track may take a detection of the other class. Car and Scooter look very different and YOLO
    # rarely flips the class of one object between them; a cross-class match of a confirmed track is an association
    # error (T2-6: a Scooter track pulled onto a row of parked cars, Test M01 #5 / M03 #17 / M01 #9; a Car track pulled
    # onto parked scooters, Test M04 #24, Dev #15). Dev: all 33 output rows updated by an other-class detection are
    # non-TRACK; Test: 260 rows.
    same_class: bool = False
    # Track02: class-specific caps (m, 0 = use the global ones). Ground / height cues lose ~z^2 / (f h) metres per pixel
    # of box error (1.4 m / px at 50 m), so Car depth errors pass the 4 m scoring radius beyond ~45 m (Dev: median
    # 4.4 m at 40-60 m) while Scooter errors stay ~1 m (the network cue is good on small objects).
    max_out_range_car: float = 0.0
    act_max_range_car: float = 0.0
    # Track02: robust 3D update of image-associated measurements. IoU association is right about the image box but the
    # lifted depth can jump to another object along the same ray (front / back vehicles overlap in the image). With
    # robust_d2 > 0 an innovation with Mahalanobis d2 > robust_d2 re-initialises a tentative track at the measurement
    # (velocity reset: its first box was another object or an outlier) and is down-weighted for a confirmed track
    # (R scaled by d2 / robust_d2, Huber-like), so one jump no longer becomes a 15-25 m/s velocity.
    robust_d2: float = 0.0
    # Track02: a moving scooter rides on the road. Dev M02 (Mask2Former Cityscapes 'road' share under the ground contact,
    # score >= 0.5): TRACK scooters 98 % >= 0.5, unannotated (parked) scooters 67 %; sidewalk / arcade parking rows are
    # the rest. With scooter_road_min > 0 a Scooter is activated only while the mean road share of its last 10
    # associated detections reaches it. Needs the semantic cache (variant seg=m2f_cs). Cars are not gated: a car behind
    # another car stands on 'car' pixels (TRACK cars: only 70 % >= 0.5).
    scooter_road_min: float = 0.0
    # Track02: optical-flow motion cue (scripts/cache_flow.py, variant flow=raft_l). The camera motion between the
    # previous and the current image is fitted to the background flow; for a static object the flow inside its box must
    # follow that motion. Per measurement: lateral residual (px, independent of depth) -> m/s with the camera depth and
    # the camera time step; radial residual / static parallax rho (0 static, -1 moving with the ego, > 0 oncoming), only
    # informative when the parallax >= flow_plx_min px. Track summary = medians of the last flow_n samples; radial speed
    # = |median rho| * ego speed. Dev M02 single detections: motion >= 0.3 for 76 % of moving TRACK, 11 % of parked.
    flow_mode: str = 'off'                   # comma list: 'veto' (no activation while the flow says still) |
                                             # 'confirm' (KF activation also needs flow motion when it is informative) |
                                             # 'suffice' (clear flow motion activates without waiting for the KF test) |
                                             # 'hold' (no output while the flow says still and never saw it move)
    flow_n: int = 8
    flow_min_n: int = 4
    flow_min_inf: int = 3                    # informative radial samples needed for a radial verdict
    flow_plx_min: float = 3.0
    flow_static_v: float = 0.5               # m/s
    flow_move_v: float = 1.0                 # m/s
    flow_suffice_v: float = 2.0              # m/s, 'suffice' mode: informative flow motion this fast activates directly
    flow_zfused: bool = False                # evaluate the static parallax at the fused depth instead of the raw network
                                             # depth of the box (the network compresses far depths: a parked car at 55 m
                                             # reads rho ~ -0.25, i.e. 'moving with the ego' at ~3 m/s)
    flow_defer: bool = False                 # 'confirm': a young track (<= 2 flow_min_n measurements) with fewer than
                                             # flow_min_n flow samples waits instead of latching on the KF test alone
    # Track02: rho = z_used / z_true - 1 for a static object, z_used = the network depth the static parallax is
    # predicted with, so a network depth error e alone gives |rho| ~ |e| (Test: parked cars at 25-45 m read rho -0.1 to
    # -0.4, i.e. 1-4 m/s 'radial motion' at a 10 m/s ego, and pass the 1 m/s confirm test; moving cars read |rho| >= 0.6).
    # With flow_rho_k > 0 only the part of |rho| beyond flow_rho_k x the network depth's relative std at this depth (its
    # Dev error table, passed with each flow sample) counts as radial motion: |v_rad| = max(0, |rho| - k sig) * |v_ego|.
    flow_rho_k: float = 0.0
    # The network depth error is one-sided at range (DAv2 compresses far depths: Dev cars log error median -0.12 at
    # 35 m, -0.24 at 43 m, q84 ~ 0), but the sig table folds that bias into a symmetric spread (0.17 / 0.36), so
    # |rho| - k sig also cancels the rho ~ +0.7 of oncoming cars at 30-45 m (Test: 2-6 frames late). With
    # flow_rho_signed (needs flow_rho_k > 0) the static band is [exp(mu - k s_lo) - 1, exp(mu + k s_hi) - 1] from the
    # signed Dev table passed with each sample (pipeline.FLOW_NET_ERR) and only the part of the median rho outside
    # it counts as radial motion. 1: both edges signed; 2: only the upper edge (rho > 0) signed, rho < 0 keeps
    # |rho| - k sig: the negative tail also holds box contamination by background / occluders (Dev q2.5 -0.25 at
    # 10-20 m, Test M01 parked car rho -0.27 at 25-30 m), which the signed semi-spread underestimates, while a
    # network depth reading far (rho > 0 for a static object) stays rare at every range.
    flow_rho_signed: int = 0
    # Track02: a scooter waiting in traffic (red light, queue) is TRACK although it does not move (Dev S_465: 42 frames,
    # never output). It has a rider, stands on the road and is aligned with the lane, so a vehicle driving along the road
    # sees it end-on (merged rider + scooter box w/h ~0.45). Scooters parked at the curb stand perpendicular to it and are
    # seen side-on (w/h ~1.1); people sitting on them were the false releases of the plain rider release (Kaggle 2A -1.6).
    # With rider_release > 0, a Scooter whose lifetime rider share reaches rider_release and whose median box w/h over its
    # last 10 associated detections is below rider_release_aspect is activated without the motion test. Use together with
    # scooter_road_min (the road requirement is checked first).
    rider_release: float = 0.0
    rider_release_aspect: float = 0.8
    # Track02: 3D outlier rejection for confirmed tracks. The image association can be right about the box region while
    # the lifted depth belongs to another object or is a gross cue failure (Test M04: a car tracked at 83-98 m took a
    # 16 x 34 px box lifted to 49 m; the state jumped 37 m in one frame, the KF learned 11 m/s and the sticky activity
    # flag latched on a parked car). Down-weighting (robust_d2) still moves the state; with reject_d2 > 0 a confirmed
    # track whose 3D innovation has Mahalanobis d2 > reject_d2 keeps its state (the box, class votes and cue histories
    # are still updated); after reject_n consecutive rejections the state itself is taken as wrong and re-initialised at
    # the measurement with a fresh velocity.
    reject_d2: float = 0.0
    reject_n: int = 3
    # Track02: velocity learned outside the activation range is not trusted. Far-range depth is compressed (all three
    # cues under-read 60-130 m), so while the ego approaches a parked car the KF learns a false velocity "moving with
    # the ego"; the activity test is only gated by range, so the track activated on its very first frame inside
    # act_max_range(_car) (Test M01 #11-13, M03 #16, M04 #13 / #27, Dev #15). With gate_vel_sig > 0, a track that has
    # been seen outside the range gets gate_vel_sig^2 added to its velocity covariance on its first frame back inside
    # (a fresh-track velocity prior when = sig_v0), so the activity chi2 must be rebuilt from in-range measurements.
    # gate_vel_zero=1: re-initialise the velocity instead (v = 0, velocity block = gate_vel_sig^2 I, uncorrelated with
    # the position), i.e. forget the far-range velocity mean as well, not only its confidence.
    gate_vel_sig: float = 0.0
    gate_vel_zero: int = 0


class Track:
    __slots__ = ('x', 'P', 'hits', 'tsu', 'age', 'votes', 'active', 'out_id', 'out_cls',
                 'box', 'box_uv', 'box_z', 'uid', 'log', 'hist', 'rider_n', 'meas_n', 'ibox', 'act_by', 'moved_img', 'rider_hist', 'road_hist',
                 'img_state', 'flow_hist', 'moved_flow', 'pred_box', 'last_out', 'aspect_hist', 'n_rej',
                 'out_gate')
    _count = 0

    def __init__(self, z, R, cls, score, sig_v0):
        Track._count += 1
        self.uid = Track._count     # internal id (debug / logging only)
        self.log = None             # optional per-update debug list
        self.hist = []              # recent (t_s, z_world, R_inv, cam_world) for the static test
        self.rider_n = 0            # associated Scooter detections with a rider
        self.rider_hist = []        # recent rider flags (bool) of associated detections
        self.road_hist = []         # recent road shares under the ground contact of associated detections
        self.meas_n = 0
        self.ibox = []              # recent (t_s, u_centre, box height, camera depth, ego pose) for the image test
        self.act_by = None          # which cue activated the track (diagnostics)
        self.moved_img = False      # static camera: the box has been seen moving in the image
        self.img_state = None       # last image-motion verdict ('moving' | 'static' | None)
        self.flow_hist = []         # recent (rho or nan, lateral m/s) optical-flow motion samples
        self.moved_flow = False     # the optical-flow cue has seen this track move (informative, >= flow_move_v)
        self.pred_box = None        # image box predicted for the current frame (IoU association / coasting)
        self.last_out = False       # output at its last measured frame (static-camera coasting)
        self.aspect_hist = []       # recent box width / height of associated detections (rider_release)
        self.n_rej = 0              # consecutive 3D-rejected measurements (reject_d2)
        self.out_gate = 0           # 0 never outside the activation range, 1 seen outside, 2 velocity prior reset
        self.x = np.r_[z, 0.0, 0.0]
        self.P = np.zeros((5, 5))
        self.P[:3, :3] = R
        self.P[3:, 3:] = np.eye(2) * sig_v0 ** 2
        self.hits, self.tsu, self.age = 1, 0, 1
        self.votes = {cls: score}
        self.active = False
        self.out_id = None
        self.out_cls = None
        self.box = None       # last associated 2D box
        self.box_uv = None    # projection of the filtered 3D centre at that time
        self.box_z = None     # camera depth of the filtered 3D centre at that time

    @property
    def cls(self):
        return self.out_cls or max(self.votes, key=self.votes.get)


H = np.hstack([np.eye(3), np.zeros((3, 2))])


def _iou_matrix(A, B):
    A, B = np.asarray(A, float).reshape(-1, 4), np.asarray(B, float).reshape(-1, 4)
    ix = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda X: (X[:, 2] - X[:, 0]) * (X[:, 3] - X[:, 1])  # noqa: E731
    return inter / np.maximum(area(A)[:, None] + area(B)[None, :] - inter, 1e-9)


class OnlineTracker:
    def _img_flags(self):
        m = self.cfg.img_mode
        if m in ('off', ''):
            return set()
        f = set(m.split(','))
        if 'both' in f:
            f |= {'suffice', 'veto'}
        return f

    def __init__(self, cfg=None):
        self.cfg = cfg or TrackerConfig()
        self.reset()

    def reset(self):
        """Call at the start of every sequence."""
        self.tracks = []
        self.next_id = 1
        self.last_ts = None
        self.flows = {}          # source -> list of world xy points (ego path, moving tracks)
        self.T_we = None
        self.ego_hist = []       # recent (t_s, ego xy) for the ego velocity
        self.v_ego = np.zeros(2)
        self.cam_w = None

    # ---------------------------------------------------------------- models
    def _F_Q(self, dt, cls):
        F = np.eye(5)
        F[0, 3] = F[1, 4] = dt
        q = self.cfg.q_acc[cls] ** 2
        Q = np.zeros((5, 5))
        for p, v in ((0, 3), (1, 4)):
            Q[p, p] = q * dt ** 4 / 4
            Q[p, v] = Q[v, p] = q * dt ** 3 / 2
            Q[v, v] = q * dt ** 2
        Q[2, 2] = self.cfg.q_z ** 2 * dt
        return F, Q

    def _meas_cov_ego(self, p_ego):
        c = self.cfg
        ray = p_ego - np.asarray(c.cam_pos_ego)
        r = max(np.linalg.norm(ray), 1e-3)
        u = ray / r
        lat = np.cross([0.0, 0.0, 1.0], u)
        n = np.linalg.norm(lat)
        lat = lat / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
        up = np.cross(u, lat)
        s = [c.sig_ray[0] + c.sig_ray[1] * r, c.sig_lat[0] + c.sig_lat[1] * r, c.sig_up[0] + c.sig_up[1] * r]
        B = np.stack([u, lat, up], axis=1)
        return B @ np.diag(np.square(s)) @ B.T

    @staticmethod
    def _project(cam, p_world, T_ego_world):
        """cam = (T_cam_ego, K, D). Returns (uv, depth) of a world point."""
        T_cam_ego, K, D = cam
        pc = transform(T_cam_ego @ T_ego_world, p_world)[0]
        if pc[2] <= 0.2:
            return None, pc[2]
        uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), K, D)
        return uv[0, 0], pc[2]

    # ---------------------------------------------------------------- step
    def step(self, timestamp_ns, T_world_ego, dets, duplicate=False, cam=None, out_pose=None, out_ts_ns=None):
        """dets: list of (cls, xyz_ego, score[, R_ego 3x3[, box x1y1x2y2]]).
        cam: (T_cam_ego, K, D), needed for assoc='iou'.
        timestamp_ns / T_world_ego: time and ego pose of the measurement (image).
        out_pose / out_ts_ns: ego frame and time of the reported positions (default: measurement ones);
        the state is extrapolated with its velocity for reporting only (the filter is not changed).
        Returns [(track_id, cls, x, y, z)] in the output ego frame."""
        c = self.cfg
        ts = int(timestamp_ns)
        dt = 0.0 if self.last_ts is None else max(0.0, (ts - self.last_ts) * 1e-9)
        self.last_ts = ts
        for tr in self.tracks:
            if dt > 0:
                F, Q = self._F_Q(dt, tr.cls)
                tr.x = F @ tr.x
                tr.P = F @ tr.P @ F.T + Q
            tr.age += 1

        T_ego_world = inv_T(T_world_ego)
        self.T_we = T_world_ego
        self.fx = float(cam[1][0, 0]) if cam is not None else None
        self.cx = float(cam[1][0, 2]) if cam is not None else None
        self.cam_h = 2.0 * float(cam[1][1, 2]) if cam is not None else None
        self._add_flow('ego', T_world_ego[:2, 3])
        if not duplicate:
            self.ego_hist.append((ts * 1e-9, T_world_ego[:2, 3].copy()))
            if len(self.ego_hist) > 5:
                self.ego_hist.pop(0)
            (t0, p0), (t1, p1) = self.ego_hist[0], self.ego_hist[-1]
            self.v_ego = (p1 - p0) / (t1 - t0) if t1 - t0 > 1e-3 else np.zeros(2)
        Rwe = T_world_ego[:3, :3]
        cam_w = None
        if cam is not None:   # camera centre in the world frame (for the depth-scale nuisance)
            Rc, tc = cam[0][:3, :3], cam[0][:3, 3]
            cam_w = transform(T_world_ego, -Rc.T @ tc)[0]
        self.cam_w = cam_w
        Z, Rs, cls_d, sc, boxes, riders, roads, flows = [], [], [], [], [], [], [], []
        if not duplicate:  # a repeated image carries no new information
            for d in dets:
                cls, p_ego, score = d[:3]
                if score < c.low_score:
                    continue
                p_ego = np.asarray(p_ego, dtype=float)
                R_ego = np.asarray(d[3], dtype=float) if len(d) > 3 and d[3] is not None else self._meas_cov_ego(p_ego)
                Z.append(transform(T_world_ego, p_ego)[0])
                Rs.append(Rwe @ R_ego @ Rwe.T)
                cls_d.append(cls)
                sc.append(float(score))
                boxes.append(d[4] if len(d) > 4 else None)
                riders.append(bool(d[5]) if len(d) > 5 else False)
                roads.append(float(d[6]) if len(d) > 6 else 0.0)
                fl = d[7] if len(d) > 7 else None
                if fl is not None and cam is not None:
                    r_par, r_perp, plx, fdt = fl[:4]
                    if c.flow_zfused and len(fl) > 5 and np.isfinite(fl[4]) and np.isfinite(fl[5]) and fl[5] > 0.5:
                        plx2 = plx * fl[4] / fl[5]          # static parallax at the fused depth
                        r_par, plx = r_par + plx - plx2, plx2
                    zcam = float((cam[0][:3, :3] @ p_ego + cam[0][:3, 3])[2])
                    rho = r_par / plx if plx >= c.flow_plx_min else np.nan
                    band = tuple(fl[7]) if len(fl) > 7 else (np.nan, np.nan, np.nan)
                    fl = (rho, r_perp * zcam / float(cam[1][0, 0]) / max(fdt, 1e-3),
                          float(fl[6]) if len(fl) > 6 else np.nan) + band
                flows.append(fl)
        sc = np.array(sc)
        high = list(np.flatnonzero(sc >= c.high_score))
        low = list(np.flatnonzero(sc < c.high_score))
        use_iou = c.assoc == 'iou' and cam is not None

        pred_boxes = {}
        if use_iou:
            for i, tr in enumerate(self.tracks):
                if tr.box is None:
                    continue
                uv, z = self._project(cam, tr.x[:3], T_ego_world)
                if uv is None or tr.box_uv is None:
                    continue
                s = tr.box_z / z
                x1, y1, x2, y2 = tr.box
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                ncx, ncy = uv[0] + (cx - tr.box_uv[0]) * s, uv[1] + (cy - tr.box_uv[1]) * s
                hw, hh = 0.5 * (x2 - x1) * s, 0.5 * (y2 - y1) * s
                pred_boxes[i] = (ncx - hw, ncy - hh, ncx + hw, ncy + hh)
        for i, tr in enumerate(self.tracks):
            tr.pred_box = pred_boxes.get(i)

        all_t = list(range(len(self.tracks)))
        confirmed = [i for i in all_t if self.tracks[i].hits >= c.min_hits]
        pairs = []

        def run(tidx, didx, mode):
            got = self._associate(tidx, didx, Z, Rs, cls_d, boxes, pred_boxes, mode)
            pairs.extend(got)
            mt, md = {p[0] for p in got}, {p[1] for p in got}
            return [t for t in tidx if t not in mt], [d for d in didx if d not in md]

        if use_iou:
            rest_t, rest_high = run(all_t, high, 'iou')
            rest_t, rest_high = run(rest_t, rest_high, 'maha')
            rest_conf = [t for t in rest_t if t in confirmed]
            rest_conf, _ = run(rest_conf, low, 'iou')
            run(rest_conf, [d for d in low if d not in {p[1] for p in pairs}], 'maha')
        else:
            rest_t, rest_high = run(all_t, high, 'maha')
            run([t for t in rest_t if t in confirmed], low, 'maha')
        unmatched_high = [d for d in high if d not in {p[1] for p in pairs}]

        for ti, di in pairs:
            tr = self.tracks[ti]
            if c.heading_offset and cam_w is not None:
                Z[di] = self._heading_shift(tr, Z[di], cam_w)
            skip_3d = False
            if c.reject_d2 > 0 and tr.hits >= c.min_hits:
                y = Z[di] - tr.x[:3]
                if float(y @ np.linalg.solve(tr.P[:3, :3] + Rs[di], y)) > c.reject_d2:
                    tr.n_rej += 1
                    if tr.n_rej >= c.reject_n:     # consistently far from the state: the state is wrong
                        tr.x = np.r_[Z[di], 0.0, 0.0]
                        tr.P = np.zeros((5, 5))
                        tr.P[:3, :3] = Rs[di]
                        tr.P[3:, 3:] = np.eye(2) * c.sig_v0 ** 2
                        tr.hist = []
                        tr.n_rej = 0
                    skip_3d = True
                else:
                    tr.n_rej = 0
            if skip_3d:
                pass
            elif c.robust_d2 > 0:
                y = Z[di] - tr.x[:3]
                d2 = float(y @ np.linalg.solve(tr.P[:3, :3] + Rs[di], y))
                if d2 > c.robust_d2 and tr.hits < c.min_hits:
                    tr.x = np.r_[Z[di], 0.0, 0.0]
                    tr.P = np.zeros((5, 5))
                    tr.P[:3, :3] = Rs[di]
                    tr.P[3:, 3:] = np.eye(2) * c.sig_v0 ** 2
                    tr.hist = []
                elif d2 > c.robust_d2:
                    self._update(tr, Z[di], Rs[di] * (d2 / c.robust_d2))
                else:
                    self._update(tr, Z[di], Rs[di])
            else:
                self._update(tr, Z[di], Rs[di])
            if not skip_3d or tr.n_rej == 0:
                self._push_hist(tr, ts, Z[di], Rs[di], cam_w)
            tr.meas_n += 1
            tr.rider_n += int(riders[di])
            tr.road_hist.append(roads[di])
            if flows[di] is not None:
                tr.flow_hist.append(flows[di])
                if len(tr.flow_hist) > c.flow_n:
                    tr.flow_hist.pop(0)
            if len(tr.road_hist) > 10:
                tr.road_hist.pop(0)
            if boxes[di] is not None:
                tr.aspect_hist.append(self._aspect(boxes[di]))
                if len(tr.aspect_hist) > 10:
                    tr.aspect_hist.pop(0)
            if c.rider_window > 0:
                tr.rider_hist.append(bool(riders[di]))
                if len(tr.rider_hist) > c.rider_window:
                    tr.rider_hist.pop(0)
            tr.votes[cls_d[di]] = tr.votes.get(cls_d[di], 0.0) + sc[di]
            tr.hits += 1
            tr.tsu = 0
            if use_iou and boxes[di] is not None:
                self._set_box(tr, boxes[di], cam, T_ego_world)
                self._push_ibox(tr, ts, boxes[di], T_world_ego, self._occ_share(di, boxes))
        updated = {ti for ti, _ in pairs}
        for i, tr in enumerate(self.tracks):
            if i not in updated and not duplicate:
                tr.tsu += 1
        self.tracks = [t for t in self.tracks
                       if t.tsu <= (c.max_age if t.hits >= c.min_hits else c.tentative_max_age)]
        for di in unmatched_high:
            tr = Track(Z[di], Rs[di], cls_d[di], sc[di], c.sig_v0)
            self._push_hist(tr, ts, Z[di], Rs[di], cam_w)
            tr.meas_n, tr.rider_n = 1, int(riders[di])
            tr.road_hist = [roads[di]]
            tr.aspect_hist = [self._aspect(boxes[di])] if boxes[di] is not None else []
            tr.flow_hist = [flows[di]] if flows[di] is not None else []
            tr.rider_hist = [bool(riders[di])] if c.rider_window > 0 else []
            if use_iou and boxes[di] is not None:
                self._set_box(tr, boxes[di], cam, T_ego_world)
                self._push_ibox(tr, ts, boxes[di], T_world_ego, self._occ_share(di, boxes))
            self.tracks.append(tr)

        for tr in self.tracks:     # moving, active tracks extend the traffic-flow map
            if tr.active and tr.tsu == 0 and np.hypot(tr.x[3], tr.x[4]) >= c.flow_min_speed:
                self._add_flow(tr.uid, tr.x[:2])
        T_ego_world_out = inv_T(out_pose) if out_pose is not None else T_ego_world
        dt_out = 0.0 if out_ts_ns is None else (int(out_ts_ns) - ts) * 1e-9
        out = []
        flags = self._img_flags()
        for tr in self.tracks:
            if flags and tr.tsu == 0:
                tr.img_state = self.image_motion(tr)
                tr.moved_img |= tr.img_state == 'moving'
        fhold = 'hold' in c.flow_mode.split(',')
        flow_still = set()
        if fhold:
            for tr in self.tracks:
                fl = self._flow_motion(tr) if tr.tsu == 0 else None
                if fl is None or fl[1] is None:
                    continue
                v = float(np.hypot(fl[0], fl[1]))
                tr.moved_flow |= v >= c.flow_move_v
                if v < c.flow_static_v:
                    flow_still.add(tr.uid)
        for tr in self.tracks:
            if tr.hits < c.min_hits:
                continue
            if tr.tsu > c.coast_output and not (c.coast_static > 0 and tr.tsu <= c.coast_static and self._coast_ok(tr)):
                continue
            if tr.tsu == 0:
                tr.last_out = False
            if c.activity_gate and not tr.active:
                amr = c.act_max_range_car if (c.act_max_range_car > 0 and tr.cls == 'Car') else c.act_max_range
                if amr > 0:
                    pe = transform(T_ego_world, tr.x[:3])[0]
                    if np.hypot(pe[0], pe[1]) > amr:
                        if tr.out_gate == 0:
                            tr.out_gate = 1
                        continue
                    if c.gate_vel_sig > 0 and tr.out_gate == 1:
                        tr.out_gate = 2     # first frame back inside: far-range velocity evidence -> fresh prior
                        if c.gate_vel_zero:
                            tr.x[3:5] = 0.0
                            tr.P[3:5, :] = 0.0
                            tr.P[:, 3:5] = 0.0
                            tr.P[3:5, 3:5] = np.eye(2) * c.gate_vel_sig ** 2
                        else:
                            tr.P[3:5, 3:5] += np.eye(2) * c.gate_vel_sig ** 2
                tr.active = self._is_active(tr)
                if not tr.active:
                    continue
            if 'hold' in flags and tr.img_state == 'static' and not tr.moved_img and tr.act_by != 'xwait':
                continue          # static camera: confidently still and never seen moving -> parked-like, no output
            if fhold and tr.uid in flow_still and not tr.moved_flow and tr.act_by != 'rider_lane':
                continue          # moving ego: the flow says still and has never seen it move (activated by a velocity
                                  # spike before enough flow samples existed) -> no output while that holds
            pw = tr.x[:3] + np.r_[tr.x[3:5], 0.0] * dt_out
            p = transform(T_ego_world_out, pw)[0]
            mor = c.max_out_range_car if (c.max_out_range_car > 0 and tr.cls == 'Car') else c.max_out_range
            if mor > 0 and np.hypot(p[0], p[1]) > mor:
                continue          # keep tracking, but do not output (and do not fix id / class yet)
            if tr.out_id is None:
                tr.out_cls = max(tr.votes, key=tr.votes.get)
                tr.out_id = str(self.next_id)
                self.next_id += 1
            out.append((tr.out_id, tr.out_cls, float(p[0]), float(p[1]), float(p[2])))
            if tr.tsu == 0:
                tr.last_out = True
        return out

    def _coast_ok(self, tr):
        """Static-camera coasting: active, output at its last measured frame, camera unmoved since its last box,
        predicted box inside the image by coast_margin."""
        c = self.cfg
        if not (tr.active and tr.last_out and tr.pred_box is not None and tr.ibox and self.cx is not None):
            return False
        Ts, T = tr.ibox[-1][4], self.T_we
        dR = Ts[:3, :3].T @ T[:3, :3]
        ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        if np.linalg.norm(Ts[:3, 3] - T[:3, 3]) > c.img_pose_tol[0] or ang > c.img_pose_tol[1]:
            return False
        x1, y1, x2, y2 = tr.pred_box
        m = c.coast_margin
        return x1 >= m and y1 >= 0 and x2 <= 2.0 * self.cx - m and y2 <= self.cam_h - m

    def _push_hist(self, tr, ts, z, R, cam_w=None):
        tr.hist.append((ts * 1e-9, np.asarray(z, float), np.linalg.inv(R),
                        np.zeros(3) if cam_w is None else cam_w))
        if len(tr.hist) > max(self.cfg.lrt_window, self.cfg.robust_act_n):
            tr.hist.pop(0)

    def _is_active(self, tr):
        a = self._is_active_cues(tr)
        if a:
            tr.act_by = a
        return bool(a)

    def _is_active_cues(self, tr):
        c = self.cfg
        flags = self._img_flags()
        img = tr.img_state if flags else None
        if img == 'moving' and 'suffice' in flags:
            return 'img'
        if c.xwait and img == 'static' and tr.cls == 'Scooter' and self._cross_waiting(tr):
            return 'xwait'
        veto = img == 'static' and 'veto' in flags
        if c.scooter_road_min > 0 and tr.cls == 'Scooter' and tr.road_hist and float(np.mean(tr.road_hist)) < c.scooter_road_min:
            return None
        if c.rider_mode != 'off' and tr.cls == 'Scooter':
            if c.rider_window > 0:
                has_rider = sum(tr.rider_hist) >= c.rider_min_ratio * max(len(tr.rider_hist), 1)
            else:
                has_rider = tr.rider_n >= c.rider_min_ratio * max(tr.meas_n, 1)
            if not has_rider:
                return False            # a scooter without a rider is parked
            if (c.rider_release > 0 and tr.rider_n >= c.rider_release * max(tr.meas_n, 1) and tr.aspect_hist
                    and float(np.median(tr.aspect_hist)) < c.rider_release_aspect):
                return 'rider_lane'     # rider, on the road, lane-aligned (end-on): waiting in traffic
            if c.rider_mode == 'suffice':
                return 'rider'
            if c.rider_chi2 > 0 and c.activity == 'kf':
                v = tr.x[3:5]
                m2 = float(v @ np.linalg.solve(tr.P[3:5, 3:5], v))
                vmin = c.rider_v_active if c.rider_v_active > 0 else c.v_active
                if np.linalg.norm(v) >= vmin and m2 >= c.rider_chi2:
                    return 'rider_kf'
        if img == 'moving' and 'fast' in flags:
            return 'imgfast'              # static camera: clear image motion (after the rider requirement above)
        if veto:
            return None
        fl = self._flow_motion(tr) if c.flow_mode != 'off' else None
        modes = c.flow_mode.split(',')
        if fl is not None and 'veto' in modes and fl[1] is not None and np.hypot(fl[0], fl[1]) < c.flow_static_v:
            return None                    # the flow inside the box follows the static background
        if fl is not None and 'suffice' in modes and fl[1] is not None and np.hypot(fl[0], fl[1]) >= c.flow_suffice_v:
            return 'flow'
        if self._is_moving(tr):
            if 'confirm' in modes:
                if fl is None and c.flow_defer and tr.meas_n <= 2 * c.flow_min_n:
                    return None            # wait for enough flow samples before the sticky decision
                if fl is not None and fl[1] is not None and np.hypot(fl[0], fl[1]) < c.flow_move_v:
                    return None
            return 'kf'
        if c.lane_mode != 'off' and tr.hits >= c.lane_min_hits and self._in_lane(tr.x[:2]):
            return 'lane'
        return None

    def _flow_motion(self, tr):
        """(|lateral m/s|, |radial m/s| or None) from the medians of the last flow_n flow samples; None if too few."""
        c = self.cfg
        h = tr.flow_hist[-c.flow_n:]
        if len(h) < c.flow_min_n:
            return None
        v_lat = abs(float(np.median([s_[1] for s_ in h])))
        rh = [s_[0] for s_ in h if np.isfinite(s_[0])]
        if len(rh) < c.flow_min_inf:
            return v_lat, None
        m = float(np.median(rh))
        a = abs(m)
        if c.flow_rho_k > 0:
            bd = [s_[3:6] for s_ in h if np.isfinite(s_[0]) and len(s_) > 5 and np.all(np.isfinite(s_[3:6]))]
            tol = [s_[2] for s_ in h if np.isfinite(s_[0]) and len(s_) > 2 and np.isfinite(s_[2])]
            if c.flow_rho_signed and bd and (c.flow_rho_signed == 1 or m > 0):
                mu, s_lo, s_hi = np.median(np.array(bd, float), axis=0)
                lo = float(np.expm1(mu - c.flow_rho_k * s_lo))
                hi = float(np.expm1(mu + c.flow_rho_k * s_hi))
                a = max(0.0, m - hi, lo - m)
            elif tol:
                a = max(0.0, a - c.flow_rho_k * float(np.median(tol)))
        return v_lat, a * float(np.linalg.norm(self.v_ego))

    @staticmethod
    def _aspect(box):
        x1, y1, x2, y2 = box
        return (x2 - x1) / max(y2 - y1, 1.0)

    def _cross_waiting(self, tr):
        c = self.cfg
        if tr.meas_n < c.xwait_min_meas or tr.rider_n < c.rider_min_ratio * tr.meas_n or len(tr.ibox) < c.xwait_min_meas:
            return False
        asp = np.median([(s_[6] - s_[5]) / max(s_[2], 1.0) for s_ in tr.ibox[-c.xwait_min_meas:]])
        return asp >= c.xwait_aspect and float(np.mean(tr.road_hist)) >= c.xwait_road

    def _discount_radial(self, tr, v):
        """Shrink the line-of-sight velocity component towards 0 by kappa * |ego velocity along the line of sight|."""
        ray = tr.x[:2] - self.cam_w[:2]
        n = np.linalg.norm(ray)
        if n < 1e-3:
            return v
        u = ray / n
        vr = float(v @ u)
        allow = self.cfg.ego_radial_kappa * abs(float(self.v_ego @ u))
        vr_new = np.sign(vr) * max(0.0, abs(vr) - allow)
        return v + (vr_new - vr) * u

    def _heading_shift(self, tr, z, cam_w):
        """Move the measured centre along the camera ray by off(phi) - off_end, phi = heading vs ray angle."""
        c = self.cfg
        v = tr.x[3:5]
        sp = float(np.linalg.norm(v))
        if sp < c.heading_min_speed or np.sqrt(np.trace(tr.P[3:5, 3:5])) > 0.5 * sp:
            return z
        ray = np.asarray(z, float) - cam_w
        rh = ray[:2] / max(np.linalg.norm(ray[:2]), 1e-6)
        hd = v / sp
        cos_p, sin_p = abs(float(hd @ rh)), abs(float(hd[0] * rh[1] - hd[1] * rh[0]))
        cls = tr.cls
        off_end = c.off_end.get(cls, 0.0)
        delta = off_end * cos_p + c.half_width.get(cls, 0.0) * sin_p - off_end
        return z + delta * ray / max(np.linalg.norm(ray), 1e-6)

    # ------------------------------------------------ static-camera image-motion cue
    @staticmethod
    def _occ_share(di, boxes):
        """Largest share of box di covered by another detection box of the same frame."""
        b = boxes[di]
        if b is None:
            return 0.0
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        best = 0.0
        for j, o in enumerate(boxes):
            if j == di or o is None:
                continue
            iw = min(b[2], o[2]) - max(b[0], o[0])
            ih = min(b[3], o[3]) - max(b[1], o[1])
            if iw > 0 and ih > 0:
                best = max(best, iw * ih / area)
        return best

    def _push_ibox(self, tr, ts, box, T_world_ego, occ=0.0):
        if not self._img_flags() or tr.box_z is None:
            return
        x1, y1, x2, y2 = box
        tr.ibox.append((ts * 1e-9, 0.5 * (x1 + x2), max(y2 - y1, 1.0), float(tr.box_z), T_world_ego, x1, x2, occ))
        if len(tr.ibox) > max(self.cfg.img_static_n, self.cfg.img_move_n):
            tr.ibox.pop(0)

    @staticmethod
    def _theil_sen(t, y, floor=0.0):
        """Robust slope (median of pairwise slopes) and its standard error from the residual MAD
        (never below the per-sample noise floor: integer box coordinates can give a zero MAD)."""
        i, j = np.triu_indices(len(t), 1)
        dt = t[j] - t[i]
        ok = dt > 1e-6
        if ok.sum() < 3:
            return None
        b = float(np.median((y[j] - y[i])[ok] / dt[ok]))
        a = float(np.median(y - b * t))
        r = y - a - b * t
        sig = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), floor, 1e-6)
        stt = float(((t - t.mean()) ** 2).sum())
        return b, sig / np.sqrt(max(stt, 1e-9))

    def _image_velocity(self, samples):
        """(v_lateral, se, v_radial, se) in m/s from box centre column and log box height."""
        t = np.array([s_[0] for s_ in samples])
        t = t - t[0]
        u = np.array([s_[1] for s_ in samples])
        h = np.array([s_[2] for s_ in samples])
        lh = np.log(h)
        z = float(np.median([s_[3] for s_ in samples]))
        fu, fh = self.cfg.img_px_floor
        fl = self._theil_sen(t, u, fu)
        fr = self._theil_sen(t, lh, fh / float(np.median(h)))
        if fl is None or fr is None:
            return None
        return fl[0] * z / self.fx, fl[1] * z / self.fx, -fr[0] * z, fr[1] * z

    def _border_entry(self, samples):
        """Static-camera border-entry test: a box truncated by the left/right image border in every sample, whose inner
        edge moves away from that border step by step at >= v_active."""
        c = self.cfg
        x1 = np.array([s_[5] for s_ in samples])
        x2 = np.array([s_[6] for s_ in samples])
        W = 2.0 * self.cx
        if x1.max() <= 3.0 and x2.min() < W - 3.0:
            e, sg = x2, 1.0                # entering from the left: the right edge moves right
        elif x2.min() >= W - 3.0 and x1.max() > 3.0:
            e, sg = x1, -1.0               # entering from the right: the left edge moves left
        else:
            return False
        t = np.array([s_[0] for s_ in samples])
        dt = t[-1] - t[0]
        if dt <= 1e-3:
            return False
        d = sg * (e[-1] - e[0])
        if d < c.img_fast_px or (sg * np.diff(e)).min() < -2.0:
            return False
        v = sg * np.diff(e) / np.maximum(np.diff(t), 1e-3)
        if v.min() < 0.25 * v.max():
            return False
        z = float(np.median([s_[3] for s_ in samples]))
        return d / dt * z / self.fx >= c.v_active

    def _edges_fast(self, samples):
        """Fast static-camera motion test on a few samples: both box edges move the same way, step by step."""
        c = self.cfg
        x1 = np.array([s_[5] for s_ in samples])
        x2 = np.array([s_[6] for s_ in samples])
        if x1.min() <= 3.0 or x2.max() >= 2.0 * self.cx - 3.0:
            return False
        dt = samples[-1][0] - samples[0][0]
        if dt <= 1e-3:
            return False
        d1, d2 = x1[-1] - x1[0], x2[-1] - x2[0]
        if d1 * d2 <= 0 or min(abs(d1), abs(d2)) < c.img_fast_px:
            return False
        r = abs(d1) / abs(d2)
        if not 0.5 <= r <= 2.0:
            return False
        sg = np.sign(d1)
        if (sg * np.diff(x1)).min() < -2.0 or (sg * np.diff(x2)).min() < -2.0:
            return False
        # steady motion: every step at >= 1/4 of the fastest step (a box jumping once to a neighbouring parked
        # vehicle gives one large step and near-zero others)
        st = np.diff(np.array([s_[0] for s_ in samples]))
        for x in (x1, x2):
            v = sg * np.diff(x) / np.maximum(st, 1e-3)
            if v.min() < 0.25 * v.max():
                return False
        z = float(np.median([s_[3] for s_ in samples]))
        return min(abs(d1), abs(d2)) / dt * z / self.fx >= c.v_active

    def _edges_moving(self, samples):
        """Lateral motion seen by BOTH box edges (same sign, similar rate, each significant and >= v_active / 2).
        Partial occlusion or truncation moves only one edge, so it does not count; the box-height (radial) rate is
        not used because border truncation and occlusion corrupt it."""
        c = self.cfg
        if max(s_[7] for s_ in samples) > c.img_occ_max:
            return False                   # another box overlaps: its motion can move our edges
        x1 = np.array([s_[5] for s_ in samples])
        x2 = np.array([s_[6] for s_ in samples])
        W = 2.0 * self.cx
        if x1.min() <= 3.0 or x2.max() >= W - 3.0:
            return False
        t = np.array([s_[0] for s_ in samples])
        t = t - t[0]
        z = float(np.median([s_[3] for s_ in samples]))
        k = z / self.fx
        fa, fb = self._theil_sen(t, x1, c.img_px_floor[0]), self._theil_sen(t, x2, c.img_px_floor[0])
        if fa is None or fb is None:
            return False
        (va, sa), (vb, sb) = fa, fb
        va, sa, vb, sb = va * k, sa * k, vb * k, sb * k
        if va * vb <= 0:
            return False
        r = abs(va) / max(abs(vb), 1e-6)
        t2 = min((va / max(sa, 1e-3)) ** 2, (vb / max(sb, 1e-3)) ** 2)
        return (0.5 <= r <= 2.0 and min(abs(va), abs(vb)) >= 0.5 * c.v_active
                and 0.5 * abs(va + vb) >= c.v_active and t2 >= c.img_chi2)

    def image_motion(self, tr):
        """'moving' | 'static' | None, using only samples taken from the current ego pose."""
        c = self.cfg
        if self.fx is None or not tr.ibox:
            return None
        T = self.T_we
        tol_t, tol_r = c.img_pose_tol
        same = []
        for smp in reversed(tr.ibox):
            Ts = smp[4]
            dR = Ts[:3, :3].T @ T[:3, :3]
            ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
            if np.linalg.norm(Ts[:3, 3] - T[:3, 3]) > tol_t or ang > tol_r:
                break                      # camera moved since this sample: older samples are not comparable
            same.append(smp)
        same.reverse()
        fast = 'fast' in self._img_flags()
        if fast and len(same) >= c.img_fast_n and self._edges_fast(same[-c.img_fast_n:]):
            return 'moving'
        border = (fast and c.img_border_n > 0 and len(same) >= c.img_border_n
                  and self._border_entry(same[-c.img_border_n:]))
        if len(same) < c.img_min_n:
            return 'moving' if border else None
        if self._edges_moving(same[-c.img_move_n:]) or border:
            return 'moving'
        st = self._image_velocity(same[-c.img_static_n:])
        if st is not None:
            vl, sl, vr, sr = st
            if abs(vl) + c.img_veto_k * sl < c.v_active and abs(vr) + c.img_veto_k * sr < c.v_active:
                return 'static'
        return None

    # ------------------------------------------------ traffic-flow lanes (stopped-in-traffic cue)
    def _add_flow(self, key, xy, spacing=1.0, keep=200):
        pts = self.flows.setdefault(key, [])
        xy = np.asarray(xy, float)
        if not pts or np.linalg.norm(xy - pts[-1]) >= spacing:
            pts.append(xy.copy())
            if len(pts) > keep:
                pts.pop(0)

    def _in_lane(self, q):
        c = self.cfg
        T = self.T_we
        if c.lane_mode == 'corridor':
            p = T[:3, :3].T @ (np.r_[q, T[2, 3]] - T[:3, 3])
            return 0.0 <= p[0] <= 80.0 and abs(p[1]) <= c.lane_corridor
        segs = []
        heading = T[:2, 0] / max(np.linalg.norm(T[:2, 0]), 1e-9)
        segs.append((T[:2, 3], T[:2, 3] + 80.0 * heading))       # ego lane ahead
        for key, pts in self.flows.items():
            P = np.array(pts)
            if len(P) < 2:
                continue
            segs.extend(zip(P[:-1], P[1:]))
            d = P[-1] - P[max(0, len(P) - 10)]
            n = np.linalg.norm(d)
            if n > 1e-3:
                d /= n
                segs.append((P[-1], P[-1] + c.lane_ext * d))
                segs.append((P[0], P[0] - c.lane_ext * d))
        A = np.array([s_[0] for s_ in segs])
        B = np.array([s_[1] for s_ in segs])
        AB = B - A
        t = np.clip(((q - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-9), 0, 1)
        dist = np.linalg.norm(A + t[:, None] * AB - q, axis=1)
        return float(dist.min()) <= c.lane_dist

    def _is_moving(self, tr):
        c = self.cfg
        if c.activity == 'kf':
            v = tr.x[3:5]
            if c.ego_radial_kappa > 0 and self.cam_w is not None:
                v = self._discount_radial(tr, v)
            m2 = float(v @ np.linalg.solve(tr.P[3:5, 3:5], v))
            ok = np.linalg.norm(v) >= c.v_active and m2 >= c.activity_chi2
            if ok and c.robust_act_n > 0:
                if c.robust_act_veto > 0:
                    sp, se = self._robust_speed(tr, with_se=True)
                    ok = not (se is not None and sp + c.robust_act_veto * se < c.v_active)
                else:
                    ok = self._robust_speed(tr) >= c.v_active
            return ok
        stat = self.static_test(tr.hist[-c.lrt_window:], c.lrt_huber, c.lrt_scale_sigma)
        if stat is None or len(tr.hist) < c.lrt_min_n:
            return False
        d_chi2, speed = stat
        return d_chi2 >= c.lrt_chi2 and speed >= c.v_active

    def _robust_speed(self, tr, with_se=False):
        """Theil-Sen world speed (m/s) of the last robust_act_n measurements; 0 when there are too few.
        with_se: return (speed, standard error) with se from the residual MAD (None when there are too few)."""
        c = self.cfg
        h = tr.hist[-c.robust_act_n:]
        if len(h) < c.robust_act_min_n:
            return (0.0, None) if with_se else 0.0
        t = np.array([s_[0] for s_ in h])
        P = np.array([s_[1][:2] for s_ in h])
        i, j = np.triu_indices(len(t), 1)
        dt = t[j] - t[i]
        ok = dt >= c.robust_act_min_dt
        if ok.sum() < 3:
            return (0.0, None) if with_se else 0.0
        v_raw = np.median((P[j] - P[i])[ok] / dt[ok, None], axis=0)
        v = v_raw
        if c.ego_radial_kappa > 0 and self.cam_w is not None:
            v = self._discount_radial(tr, v_raw)
        sp = float(np.linalg.norm(v))
        if with_se:
            tt = t - t.mean()
            stt = max(float((tt ** 2).sum()), 1e-9)
            ses = []
            for k in range(2):     # per-axis residual scale of the robust line
                r = P[:, k] - np.median(P[:, k] - v_raw[k] * tt) - v_raw[k] * tt
                ses.append(max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 0.05) / np.sqrt(stt))
            return sp, float(np.hypot(*ses))
        if c.robust_act_z > 0 and sp > 0:
            # residuals of the robust line along the velocity direction -> standard error of the speed
            u = v / sp
            tt = t - t.mean()
            s = P @ u
            b = float(v_raw @ u)
            r = s - np.median(s - b * tt) - b * tt
            sig = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 0.05)
            se = sig / np.sqrt(max(float((tt ** 2).sum()), 1e-9))
            if sp / se < c.robust_act_z:
                return 0.0
        return sp

    @staticmethod
    def static_test(hist, huber=3.0, scale_sigma=0.15, iters=3):
        """Likelihood ratio 'static' vs 'constant horizontal velocity' for world measurements.

        Monocular depth has a per-object scale error s (e.g. true height != height prior), so a static
        point X is measured as m_k = C_k + s (X - C_k) = Y + a C_k with Y = s X, a = 1 - s and C_k the
        camera centre. While the ego approaches, a pure scale error therefore looks like motion along
        the ray; with `a` as a nuisance parameter (prior a ~ N(0, scale_sigma^2)) it is explained away.
        Moving model: m_k = Y + a C_k + v tau_k. Weighted LS with each measurement's inverse covariance;
        residuals beyond `huber` sigmas are down-weighted (association outliers).
        Returns (loss_static - loss_moving, |v| m/s).
        """
        if len(hist) < 3:
            return None
        t0 = hist[-1][0]
        rows = []
        for t, z, W, C in hist:
            A = np.zeros((3, 6))
            A[:, :3] = np.eye(3)
            A[:, 3] = C
            A[0, 4] = A[1, 5] = t - t0
            rows.append((A, z, W))
        w_prior = 1.0 / scale_sigma ** 2 if scale_sigma > 0 else 1e12

        def fit(cols):
            w = np.ones(len(rows))
            n = len(cols)
            for _ in range(iters):
                N = np.zeros((n, n))
                b = np.zeros(n)
                for k, (A, z, W) in enumerate(rows):
                    Ak = A[:, cols]
                    N += w[k] * Ak.T @ W @ Ak
                    b += w[k] * Ak.T @ W @ z
                N[3, 3] += w_prior                  # prior on a = 1 - s
                x = np.linalg.solve(N + 1e-9 * np.eye(n), b)
                r2 = np.array([float((z - A[:, cols] @ x) @ W @ (z - A[:, cols] @ x)) for A, z, W in rows])
                r = np.sqrt(np.maximum(r2, 1e-12))
                w = np.where(r <= huber, 1.0, huber / r)
            loss = np.where(r <= huber, r2, 2 * huber * r - huber ** 2).sum() + w_prior * x[3] ** 2
            return x, loss
        _, l0 = fit([0, 1, 2, 3])
        x1, l1 = fit([0, 1, 2, 3, 4, 5])
        return l0 - l1, float(np.hypot(x1[4], x1[5]))

    def _set_box(self, tr, box, cam, T_ego_world):
        uv, z = self._project(cam, tr.x[:3], T_ego_world)
        tr.box = tuple(box)
        tr.box_uv, tr.box_z = (uv, z) if uv is not None else (None, None)

    def _associate(self, tidx, didx, Z, Rs, cls_d, boxes, pred_boxes, mode):
        if not tidx or not didx:
            return []
        c = self.cfg
        cost = np.full((len(tidx), len(didx)), np.inf)
        if mode == 'iou':
            tb = [(a, ti) for a, ti in enumerate(tidx) if ti in pred_boxes]
            db = [(b, di) for b, di in enumerate(didx) if boxes[di] is not None]
            if not tb or not db:
                return []
            iou = _iou_matrix([pred_boxes[ti] for _, ti in tb], [boxes[di] for _, di in db])
            for ia, (a, ti) in enumerate(tb):
                tr = self.tracks[ti]
                for ib, (b, di) in enumerate(db):
                    if iou[ia, ib] < c.iou_min:
                        continue
                    if cls_d[di] != tr.cls and (c.same_class or (c.tent_same_class and tr.hits < c.min_hits)):
                        continue
                    S = tr.P[:3, :3] + Rs[di]
                    y = Z[di] - tr.x[:3]
                    if float(y @ np.linalg.solve(S, y)) > c.iou_gate:
                        continue
                    cost[a, b] = 1.0 - iou[ia, ib] + (c.iou_class_penalty if cls_d[di] != tr.cls else 0.0)
        else:
            for a, ti in enumerate(tidx):
                tr = self.tracks[ti]
                HPH = tr.P[:3, :3]
                for b, di in enumerate(didx):
                    if cls_d[di] != tr.cls and (c.same_class or (c.tent_same_class and tr.hits < c.min_hits)):
                        continue
                    S = HPH + Rs[di]
                    y = Z[di] - tr.x[:3]
                    d2 = float(y @ np.linalg.solve(S, y))
                    if d2 > c.gate:
                        continue
                    cost[a, b] = d2 + np.log(np.linalg.det(S)) + (
                        c.class_penalty if cls_d[di] != tr.cls else 0.0)
        finite = np.isfinite(cost)
        if not finite.any():
            return []
        u = c.unmatched_iou if mode == 'iou' else c.unmatched_maha
        if u > 0:
            return [(tidx[i], didx[j]) for i, j in _assign_with_unmatched(cost, u)]
        big = np.abs(cost[finite]).max() + 1e6
        r, k = linear_sum_assignment(np.where(finite, cost, big))
        return [(tidx[i], didx[j]) for i, j in zip(r, k) if finite[i, j]]

    @staticmethod
    def _update(tr, z, R):
        S = H @ tr.P @ H.T + R
        K = np.linalg.solve(S, H @ tr.P).T
        tr.x = tr.x + K @ (z - H @ tr.x)
        I_KH = np.eye(5) - K @ H
        tr.P = I_KH @ tr.P @ I_KH.T + K @ R @ K.T   # Joseph form
