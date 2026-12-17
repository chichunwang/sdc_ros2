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

from .body_fit import correct_body
from .vehicle_shape import VehicleShape, refine_vehicle
from .car_geometry import car_center, exit_covariance, exit_depth
from .geometry import inv_T, transform
from .vision import reid_cost, update_descriptor

# Fourier series of the pi-periodic |cos| and |sin|: 2/pi + (4/pi) sum_k c_k cos(2 k phi) with
# c_k = (-1)^(k+1) / (4k^2 - 1) for |cos| and -1 / (4k^2 - 1) for |sin|. For a wrapped normal heading
# E[cos(2k phi)] = exp(-2 k^2 sigma^2) cos(2k mu), exact for any sigma (truncation error < 1/(pi K)).
_FOURIER_K = np.arange(1, 201)
_FOURIER_COS = 4 / np.pi * (-1.0) ** (_FOURIER_K + 1) / (4 * _FOURIER_K ** 2 - 1)
_FOURIER_SIN = -4 / np.pi / (4 * _FOURIER_K ** 2 - 1)


def expected_abs_cos_sin(mu, sigma):
    """(E|cos phi|, E|sin phi|) for phi ~ wrapped N(mu, sigma^2)."""
    m = np.exp(-2 * _FOURIER_K ** 2 * sigma ** 2) * np.cos(2 * _FOURIER_K * mu)
    return 2 / np.pi + float(_FOURIER_COS @ m), 2 / np.pi + float(_FOURIER_SIN @ m)

CHI2_3_999 = 16.27   # 3-dof, 99.9 %
CHI2_2_99 = 9.21     # 2-dof, 99 %


def _contact_costs(cost, predicted, detected, eligible, sigma):
    """Discount IoU only for ambiguous rows or columns in the assignment.

    A partial silhouette can overlap the wrong rider more than the correct one.
    Compare its bottom to the bottom projected by the 3D motion model, with a
    two-pixel noise floor. Leave isolated assignments and forbidden pairs alone.
    """
    valid = np.isfinite(cost) & np.asarray(eligible, bool)[:, None]
    ambiguous = valid & ((valid.sum(axis=0) > 1) | (valid.sum(axis=1)[:, None] > 1))
    for j in np.flatnonzero(ambiguous.any(axis=0)):
        box = detected[j]
        for i in np.flatnonzero(ambiguous[:, j]):
            prior = predicted[i]
            scale = max(2., sigma * max(prior[3] - prior[1], box[3] - box[1]))
            offset = (prior[3] - box[3]) / scale
            # Cauchy weight retains a finite cost even with partial occlusion.
            weight = 1. / (1. + offset**2)
            cost[i, j] = 1. - (1. - cost[i, j]) * weight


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
    reid: float = 0.0                # cosine threshold for reappearance, zero disables appearance
    reid_car_veto: int = 0           # use appearance only to reject incompatible car returns
    min_hits: int = 3
    max_age: int = 15                        # frames without update before deletion (confirmed)
    tentative_max_age: int = 1
    scooter_bridge: str = ''  # unmatched low-score rider boxes may extend a high-score seed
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
    # Traffic-participation cue for stopped cars (moving ego). A parked car sits at the kerb, where no traffic
    # drives; a queued car stands in a travel lane that moving cars were seen to use a moment earlier. Travel
    # lanes are taken only from observed motion: past positions of released, moving Car tracks (and, with
    # 'ego', the ego's own path), each with its heading and time. A confirmed, not yet active Car is output in a
    # frame while it lies within queue_lat (lateral) and queue_long (along) of >= queue_min_src samples of one
    # other source in the last queue_age seconds. No extrapolation of the paths (lane=flow used 40 m extensions);
    # not sticky (the activity test still decides 'active'); the ID is kept if the car later starts.
    # 'band' adds the road-layout cue of right-hand traffic: kerb parking lies to the right of each direction, so
    # the lane band just left of the ego path (one lane width: the oncoming or an overtaking lane) is a travel
    # lane, never a parking strip. A stopped car there is queueing (TRACK) or stopped in the travel lane (IGNORE
    # in the GT). The lateral offset is taken from the ego's predicted path: l = y - kappa x^2 / 2 with the
    # curvature kappa from the ego's own past headings (causal). The symmetric corridor (lane=corridor, both
    # sides) was -3.7 / -4.5 on Public because the band to the right is the kerb parking row.
    # Association order (doc 10, M02 #15 frame 76): a confirmed track whose projected box overlaps a low-score
    # box (3D-consistent, iou_gate) took instead a high-score box with zero overlap in the high-score 3D stage,
    # because the low-score IoU stage only sees tracks still unmatched. 'iou_first' = comma list of classes whose
    # confirmed tracks try the low-score IoU stage before the high-score 3D stage (overlap + 3D beats 3D only).
    iou_first: str = ''
    iou_first_min: float = 0.0               # >0: the low-score box must overlap the predicted box at least this much
    iou_first_rider: bool = False            # the low-score box's rider flag must agree with the track's majority
    # Rider traffic participation (doc 10 step 4). rider_lane releases a stopped rider on the road straight away;
    # a stopped rider whose ground contact borders the sidewalk on its outer side (away from the ego lane) waits
    # at / on the kerb, not in a travel lane (Dev: all 5 non-TRACK left riders at y +9.6..+12 have outer
    # sidewalk 0.33-0.91, every TRACK rider 0). >0: no rider_lane release while the mean outer-side sidewalk
    # share of the last rider_kerb_n detections reaches this; riders seen moving (kf / flow) are not affected.
    rider_kerb: float = 0.0
    rider_kerb_n: int = 5
    # Same question from geometry: the kerb line of this frame (mot/kerb.py, inner edge of the projected sidewalk)
    # and the rider's lateral distance inside it. Dev: the non-TRACK left riders have a median of -0.96..-2.54 m
    # (on the sidewalk), every TRACK rider >= +1.4 m. On: no rider_lane release while the median distance of
    # the last rider_kerb_n detections that have a kerb line is below rider_kerb_margin.
    rider_kerb_line: bool = False
    rider_kerb_margin: float = 0.5
    layer_trace: bool = False                # diagnostics only: per-step KF prior / measurement / posterior / output
                                             # in the current ego frame (self.layer_log); no effect on output
    iou_first_nobirth: bool = False          # a high-score box left within the 3D gate of a track that took a
                                             # low-score box in that stage is contested: no new track this frame
    queue_mode: str = 'off'                  # comma list: 'flow' | 'ego' (with flow) | 'band'
    queue_band: str = '1.8:5.0'              # band: lateral interval (m, left positive) of the ego path
    queue_lat: float = 1.0                   # m, lateral tolerance to a source sample (lane half-width minus noise)
    queue_long: float = 15.0                 # m, along-path window of a source sample
    queue_age: float = 30.0                  # s, how long a traffic sample stays evidence
    queue_src_v: float = 3.0                 # m/s, minimum KF speed of a source sample
    queue_min_src: int = 3                   # samples of one source needed
    queue_min_hits: int = 5                  # detections before a stopped car can be output this way
    queue_max_v: float = 99.0                # m/s, only candidates slower than this (KF world speed)
    queue_max_range: float = 0.0             # >0: only candidates within this ego range (m); the far position
                                             # of a stopped car is not accurate enough to score (Dev: 35-40 m
                                             # 53 %, 40-45 m 20 % of rows within 2 m)
    max_out_range: float = 0.0               # >0: do not output tracks farther than this (m, ego frame)
    assoc: str = 'maha'                      # 'maha' | 'iou'
    iou_min: float = 0.1
    contact_assoc: float = 0.0    # relative bottom-row uncertainty in crowded IoU matches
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
    queue_memory: int = 0  # preserve radial traffic evidence through a red light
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
    # A positive limit also counts repeated releases toward the horizon. This
    # gate is for prediction-only reports; it never confirms or associates tracks.
    coast_rms: float = 0.0                   # max sqrt(trace(P_xyz)) in metres
    report_motion_n: int = 0                 # released frames for the reporting-only displacement velocity
    report_step_limit: int = 0               # 1: always, 2: confirmation/recovery, 3: also require a partial box
    # Reporting-only motion model: a road vehicle accelerates easily along its heading but hardly sideways. With
    # report_qlat > 0 the reporting filter's white-acceleration noise is split along / across the heading of the
    # track's (main filter) velocity: q_acc along it, report_qlat across it (m/s^2), once the speed reaches
    # report_qlat_v. A depth error of a crossing vehicle then has to look like a sideways acceleration and is damped.
    report_qlat: float = 0.0
    report_qlat_v: float = 2.0
    # New output ID after a heading reversal: a road vehicle moving at >= split_reversal_v cannot turn by more than
    # split_reversal_deg within split_reversal_k frames (Test S02 #2: a scooter hidden behind a pedestrian, and the
    # track continued on another scooter riding the other way). The past output keeps its ID; from this frame on the
    # track reports under a new one. 0 = off.
    split_reversal_k: int = 0
    split_reversal_deg: float = 120.0
    split_reversal_v: float = 2.0
    # only tracks with this many associated measurements: right after birth (often an image-edge entry with a cut box)
    # the velocity is still converging and turns spuriously (Dev M02: all six early splits were the same vehicle)
    split_reversal_min_hits: int = 0
    # For side exits only: scale the recent complete box widths by camera depth.
    exit_width_n: int = 0                    # 0 disables, otherwise minimum recent full-width observations
    exit_age: int = 5                        # max released frames since last complete width
    # heading-aware centre offset: the lift places the centre `off_end` behind the visible surface (calibrated on
    # Dev, vehicles seen end-on); seen from the side the centre is only half a vehicle width behind it.
    heading_offset: bool = False
    car_geometry: str = ''                  # static-camera reporting only
    car_occlusion: str = ''                 # partial observations on a calibrated road
    body_fit: str = ''
    vehicle_shape: str = ''                # static-camera report-only size and range evidence
    # Track02: build the wheel grid of each distinct image on the nominal ego road plane (no static background).
    # Only the reporting filter is corrected, so association and release are unchanged.
    moving_grid: bool = False
    off_end: dict = field(default_factory=lambda: dict(Car=1.8, Scooter=1.0))
    half_width: dict = field(default_factory=lambda: dict(Car=0.9, Scooter=0.35))
    heading_min_speed: float = 2.0           # m/s; the heading comes from the filtered velocity
    # Low-speed heading hold (0 = off). A vehicle cannot change its heading by more than (distance travelled) /
    # (minimum turning radius). Below the speed gate the last reliable heading is kept, its angular std grown by
    # |position - position when it was set| / heading_hold (metres, the minimum turning radius), and the centre offset
    # is the expectation of off(phi) over that heading distribution. Gate-passing measurements are unchanged.
    heading_hold: float = 0.0
    heading_hold_cls: str = 'Car,Scooter'    # classes the hold applies to (a scooter turns on a much smaller radius)
    # Soft heading (0 = off): no speed gate. The velocity direction has angular std sqrt(n' P_v n) / |v| (n: unit
    # normal to v), so a new or slow track gets the offset averaged over an almost uniform heading and the offset
    # moves continuously to the end-on / side-on value as the velocity converges. With heading_hold the less
    # uncertain of the velocity and the held heading is used, and the held one is replaced whenever the velocity
    # is at least as certain.
    heading_soft: int = 0
    heading_soft_cls: str = 'Car,Scooter'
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
    # Track01: stricter re-acquisition after an occlusion. While a confirmed track goes unmeasured its covariance grows,
    # so after ~1 s the association gates accept almost anything near the prediction (Test S02 #8: a truck hid a scooter
    # for 10 frames; the 3D stage then took a partial box 8.8 m away, lateral 3.3 m, and next a different scooter, an ID
    # switch; a track on a 54 m parked car took a passing vehicle's box 20 m nearer in the IoU stage and was released by
    # the velocity that jump taught the filter). With reacq_gap > 0, a confirmed track with >= reacq_gap frames since
    # its last measurement keeps a pair from the 3D ('maha') stage, where the boxes do not overlap, only if the
    # innovation is <= reacq_lat across the camera ray (the image position is the reliable part of a monocular
    # measurement) and <= reacq_dist in total (xy); with reacq_iou_dist > 0 an IoU-stage pair is kept only if the total
    # innovation is <= reacq_iou_dist. Legacy recipes filter after assignment.
    reacq_gap: int = 0
    reacq_lat: float = 1.5
    reacq_dist: float = 4.0
    reacq_iou_dist: float = 0.0
    reacq_direction: int = 0       # allow a continued active trajectory beyond the extra long-gap distance gate
    reacq_range_ratio: float = 0.0  # maximum fractional change of camera range after any miss
    # Track01: a confirmed track that is not yet active (released) keeps a pair from the 3D ('maha') stage, where the
    # boxes do not overlap, only if the innovation across the camera ray is <= maha_lat_inactive, at any time since
    # update (Test S02 #16: a parked scooter at 47 m took the neighbouring scooter's box, 53 px = 2.4 m sideways in one
    # frame, learned a false velocity and was released). Active tracks are exempt: turning vehicles legitimately miss
    # their prediction sideways (applied to all tracks it broke them on Test).
    maha_lat_inactive: float = 0.0
    gate_before_assignment: int = 0          # exclude invalid pairs before they can occupy another track's detection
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
    # Track02: with rider_mode=require a Scooter whose rider is not detected never activates, even when it clearly
    # drives (Test M03 #18 / M01 #5: same-direction scooters at 5-16 m, KF 6-10 m/s with sig_v ~0.9, released 10-18
    # frames late once the rider box appeared). The rider rule is there to keep parked scooters out, and a parked
    # scooter cannot read this fast: false velocities from depth bias are mostly radial and 1-4 m/s. With
    # rider_bypass_v > 0, a rider-less Scooter still activates ('kf_norider') when the KF activity test passes, its
    # (radially discounted) speed is >= rider_bypass_v m/s, and the flow is available and also sees motion
    # (>= flow_move_v); without flow samples it keeps waiting for the rider.
    # Not adopted (T2-23 + rider_bypass_v=5, track02_full_2612151421): Dev unchanged, Test +45 rows of which only 4 are
    # the early M03 #18; 41 are two tracks sliding along a row of parked scooters at a constant ~10 m ego-frame
    # position (each frame a different parked scooter, so the KF reads the ego speed). The rider rule is what stops them.
    rider_bypass_v: float = 0.0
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
    # Scooter candidate layer (12/17 22:48 review). Rider Scooter boxes below high_score (down to cand_min_score, also
    # below low_score) that no track took and that do not overlap a box a track took or a birth are linked over distinct
    # exposures outside the tracker by one-to-one IoU against the chain's image-velocity prediction. They never update
    # a track. 'promote': a chain of cand_n exposures becomes a track at this frame, filtered through its own past
    # measurements (hits = chain length, nothing written for past frames); the ordinary release gates still decide
    # output. 'inherit': a new high-score rider birth that continues a chain starts from that chain instead.
    cand_mode: str = ''
    cand_min_score: float = 0.05
    cand_n: int = 3
    cand_iou: float = 0.3
    cand_gap_s: float = 0.35                 # largest time between two exposures of a chain
    cand_hratio: float = 1.25                # box-height ratio limit between consecutive exposures
    cand_aspect: float = 0.0                 # >0: rider_lane width / height limit for chain-born tracks (end-on
                                             # rider + scooter ~0.7 m / 1.6 m = 0.44); 0: rider_release_aspect
    cand_release: str = ''                   # comma list for tracks born from a chain. 'frame': activity is decided
                                             # again every frame (not sticky); 'kerb': rider_lane needs a kerb line
                                             # measurement (missing evidence does not release); 'nolane': no
                                             # rider_lane release at all (motion evidence only)


@dataclass
class _FrameEstimate:
    """Reporting-only state [x, y, z, vx, vy] at the release time of the current frame."""
    x: np.ndarray
    P: np.ndarray
    samples: list = field(default_factory=list)
    last_release: tuple = None
    full_view: tuple = None
    grid_history: list = field(default_factory=list)
    body_history: list = field(default_factory=list)
    vehicle: VehicleShape = field(default_factory=VehicleShape)

    def release_position(self, age, ts, correction_rate, *, arm_next=True):
        """Apply a Huber bound to the position correction, not to vehicle speed.

        Predict from the last emitted point with its pre-update velocity. Only
        consecutive outputs share an anchor. Keep the posterior, covariance,
        association and coasting logic independent of the published position.
        In selective mode, arm after confirmation or a missed detection. Carry
        a pending correction only until the posterior is within reach again.
        """
        xyz = self.x[:3].copy()
        if self.last_release is not None:
            last_age, last_ts, xy, velocity = self.last_release
            if age == last_age + 1 and ts > last_ts:
                dt = (ts - last_ts) * 1e-9
                prior = xy + dt * velocity
                correction = xyz[:2] - prior
                distance = np.linalg.norm(correction)
                radius = correction_rate * dt
                if distance > radius:
                    xyz[:2] = prior + correction * (radius / distance)
                    arm_next = True
        self.last_release = (age, ts, xyz[:2].copy(), self.x[3:5].copy()) if arm_next else None
        return xyz

    def remember(self, age, ts, window):
        """One posterior per distinct matched image. Repeats and misses do not add evidence."""
        if window < 3:
            raise ValueError('motion history needs at least three releases')
        self.samples.append((age, ts, self.x[:2].copy()))
        while age - self.samples[0][0] > window:
            self.samples.pop(0)

    def adjust_prediction(self, age, dt, window, acceleration):
        """Blend the velocity prior with recent displacement for this prediction only.

        The two estimates are correlated. Use a deterministic drift, not a second
        Kalman measurement. A Cauchy weight bounds the shift by dt * a * span / 4
        and tapers it back to zero for a large jump or a bad association.
        """
        if len(self.samples) < 3 or acceleration <= 0.:
            return
        a, t0, p0 = self.samples[0]
        b, t1, p1 = self.samples[-1]
        if b - a < 3 or age - b > window or t1 <= t0:
            return
        span = (t1 - t0) * 1e-9
        dv = (p1 - p0) / span - self.x[3:5]
        beta = .5 / (1. + float(dv @ dv) / (acceleration * span) ** 2)
        self.x[:2] += dt * beta * dv

    @classmethod
    def from_capture(cls, tr, lag, covariance):
        # At birth or reinitialisation, position was measured at capture time.
        # Propagating the velocity prior also creates position/velocity covariance.
        F = np.eye(5)
        F[0, 3] = F[1, 4] = lag
        P = tr.P.copy()
        P[:3, :3] = covariance
        return cls(F @ tr.x, F @ P @ F.T)


def _report_covariance(z, R, cam_w, scale, lat_std=1., up=(0., 0., 1.)):
    """Rescale independent viewing-ray variance and horizontal bearing std for the reporting state."""
    if cam_w is None or (scale <= 1. and lat_std == 1.):
        return R
    ray = z - cam_w
    u = ray / max(np.linalg.norm(ray), 1e-6)
    if scale > 1.:
        R = R + (scale - 1.) * float(u @ R @ u) * np.outer(u, u)
    if lat_std != 1.:
        # Use the current ego vertical in world coordinates, just as in meas_cov.
        lat = np.cross(up, u)
        lat /= max(np.linalg.norm(lat), 1e-6)
        D = np.eye(3) + (lat_std - 1.) * np.outer(lat, lat)
        R = D @ R @ D.T
    return R


class Track:
    __slots__ = ('x', 'P', 'hits', 'tsu', 'age', 'votes', 'active', 'out_id', 'out_cls',
                 'box', 'box_uv', 'box_z', 'uid', 'log', 'hist', 'rider_n', 'meas_n', 'ibox', 'act_by', 'moved_img', 'rider_hist', 'road_hist',
                 'img_state', 'flow_hist', 'moved_flow', 'pred_box', 'last_out', 'aspect_hist', 'n_rej',
                 'out_gate', 'report', 'last_hit_age', 'appearance', 'vel_hist', 'seen_full_width',
                 'head_hold', 'queue_n', 'kerb_hist', 'kerb_in', 'out_shift', 'dx', 'weak_born')
    _count = 0

    def __init__(self, z, R, cls, score, sig_v0):
        Track._count += 1
        self.uid = Track._count     # internal id (debug / logging only)
        self.appearance = None
        self.log = None             # optional per-update debug list
        self.hist = []              # recent (t_s, z_world, R_inv, cam_world) for the static test
        self.rider_n = 0            # associated Scooter detections with a rider
        self.rider_hist = []        # recent rider flags (bool) of associated detections
        self.road_hist = []         # recent road shares under the ground contact of associated detections
        self.meas_n = 0
        self.ibox = []              # recent (t_s, u_centre, box height, camera depth, ego pose) for the image test
        self.seen_full_width = False
        self.head_hold = None       # (heading rad, angular std rad, xy world) of the last gate-passing velocity
        self.kerb_hist = []         # outer-side sidewalk share at the ground contact (rider_kerb)
        self.kerb_in = []           # distance (m) inside this frame's kerb line (rider_kerb_line)
        self.queue_n = 0            # frames output by the queue_mode travel-lane cue (diagnostics)
        self.out_shift = None       # (ts, world vector, det index): this frame's write-time offset (out_shift)
        self.dx = None              # out_alt: written-state minus tracking-state (5,), same gains as the KF
        self.weak_born = False      # cand_mode: born from a chain of weak boxes
        self.act_by = None          # which cue activated the track (diagnostics)
        self.moved_img = False      # static camera: the box has been seen moving in the image
        self.img_state = None       # last image-motion verdict ('moving' | 'static' | None)
        self.flow_hist = []         # recent (rho or nan, lateral m/s) optical-flow motion samples
        self.moved_flow = False     # the optical-flow cue has seen this track move (informative, >= flow_move_v)
        self.pred_box = None        # image box predicted for the current frame (IoU association / coasting)
        self.last_out = False       # output at its last measured frame (static-camera coasting)
        self.aspect_hist = []       # recent box width / height of associated detections (rider_release)
        self.vel_hist = []          # recent filtered horizontal velocities (split_reversal_k)
        self.n_rej = 0              # consecutive 3D-rejected measurements (reject_d2)
        self.out_gate = 0           # 0 never outside the activation range, 1 seen outside, 2 velocity prior reset
        self.report = None          # independent position estimate for irregular capture times
        self.x = np.r_[z, 0.0, 0.0]
        self.P = np.zeros((5, 5))
        self.P[:3, :3] = R
        self.P[3:, 3:] = np.eye(2) * sig_v0 ** 2
        self.hits, self.tsu, self.age = 1, 0, 1
        self.last_hit_age = self.age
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


def sc_ok(score, c):
    return c.cand_min_score <= score < c.high_score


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
        self._weak_history = []
        self._cands = []         # cand_mode: open chains, each a list of exposure dicts
        self._step_n = 0
        self.next_id = 1
        self._descriptors = []
        self.last_ts = None
        self.flows = {}          # source -> list of world xy points (ego path, moving tracks)
        self.traffic = []        # queue_mode: (t_s, world xy, unit heading, source) of moving cars / ego
        # diagnostics only: set to a list from outside to record every association stage (no effect on output)
        self.assoc_trace = getattr(self, 'assoc_trace', None)
        self._stage = ''
        self.T_we = None
        self.ego_hist = []       # recent (t_s, ego xy) for the ego velocity
        self.ego_head = []       # recent (t_s, ego xy, yaw) for the path curvature (queue_mode band)
        self.shift_log = []      # out_shift diagnostics of the last step: (det index, out id, ego offset)
        self.layer_log = []      # layer_trace diagnostics of the last step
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

    def _Q_heading(self, dt, tr):
        """Process noise with the horizontal acceleration split along / across the track's heading (report filter)."""
        c = self.cfg
        F, Q = self._F_Q(dt, tr.cls)
        v = tr.x[3:5]
        sp = float(np.hypot(v[0], v[1]))
        if sp < c.report_qlat_v:
            return Q
        h = v / sp
        n = np.array([-h[1], h[0]])
        A = c.q_acc[tr.cls] ** 2 * np.outer(h, h) + c.report_qlat ** 2 * np.outer(n, n)
        Q = Q.copy()
        Q[:2, :2] = A * dt ** 4 / 4
        Q[:2, 3:5] = A * dt ** 3 / 2
        Q[3:5, :2] = A * dt ** 3 / 2
        Q[3:5, 3:5] = A * dt ** 2
        return Q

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
    def step(self, timestamp_ns, T_world_ego, dets, duplicate=False, cam=None, out_pose=None, out_ts_ns=None,
             capture_ts_ns=None, *, car_net_weights=None, grid_frame=None, report_xyz=None, heading_weights=None,
             rider_memory=None, kerb_sides=None, kerb_in=None, out_shift=None, out_alt=None):
        """dets: list of (cls, xyz_ego, score[, R_ego 3x3[, box x1y1x2y2]]).
        cam: (T_cam_ego, K, D), needed for assoc='iou'.
        timestamp_ns / T_world_ego: time and ego pose of the measurement (image).
        out_pose / out_ts_ns: ego frame and time of the reported positions (default: measurement ones);
        the state is extrapolated with its velocity for reporting only (the filter is not changed).
        capture_ts_ns: estimate position at timestamp_ns from measurements at their
        own exposure times. Keep the original state and out_ts_ns for association and all release gates.
        For moving cameras use the nominal timestamp to apply only the optional
        ray variance (d[8]) and lateral std (d[9]) multipliers.
        car_net_weights / grid_frame / report_xyz / heading_weights use indices before low_score filtering.
        report_xyz: optional per-detection ego centre for the reporting filter only (None entries: use the
        association centre).
        out_shift: optional per-detection ego offset (None entries: none). It is added to the written position of
        the track this detection updated in this frame, after all output gates; the state is never changed.
        out_alt: optional per-detection ego offset alt - measurement (None entries: zero). An independent output
        filter takes the alternative measurement: because its covariance and gains equal the tracking KF's, it is
        kept as the offset dx = x_out - x, propagated with the same F, reset and gains. Association, activity,
        ids and every gate use the tracking state; only the written position adds dx.
        Returns [(track_id, cls, x, y, z)] in the output ego frame."""
        c = self.cfg
        ts = int(timestamp_ns)
        dt = 0.0 if self.last_ts is None else max(0.0, (ts - self.last_ts) * 1e-9)
        self.last_ts = ts
        obs = None
        if capture_ts_ns is not None:
            # A measured centre is p(frame) - lag * v. Subtract integer timestamps before conversion.
            lag = (ts - int(capture_ts_ns)) * 1e-9
            obs = H.copy()
            obs[0, 3] = obs[1, 4] = -lag
        for tr in self.tracks:
            if obs is None:
                tr.report = None
            elif tr.report is None:
                # The camera has just stopped. Start from the previous frame's prior.
                tr.report = _FrameEstimate(tr.x.copy(), tr.P.copy())
            if dt > 0:
                F, Q = self._F_Q(dt, tr.cls)
                tr.x = F @ tr.x
                if tr.dx is not None:
                    tr.dx = F @ tr.dx
                tr.P = F @ tr.P @ F.T + Q
                if tr.report is not None:
                    if c.report_motion_n:
                        tr.report.adjust_prediction(tr.age + 1, dt, c.report_motion_n, c.q_acc[tr.cls])
                    Qr = self._Q_heading(dt, tr) if c.report_qlat > 0 else Q
                    tr.report.x = F @ tr.report.x
                    tr.report.P = F @ tr.report.P @ F.T + Qr
            tr.age += 1

        T_ego_world = inv_T(T_world_ego)
        self.T_we = T_world_ego
        if c.layer_trace:
            ego = lambda v: transform(T_ego_world, np.asarray(v, float))[0]   # noqa: E731
            self.layer_log = []
            Rew = T_ego_world[:3, :3]
            priors = {tr.uid: (ego(tr.x[:3]), np.sqrt(max(float(tr.P[0, 0] + tr.P[1, 1]), 0.)),
                               Rew @ tr.P[:3, :3] @ Rew.T, tr.age - tr.last_hit_age) for tr in self.tracks}
        self.fx = float(cam[1][0, 0]) if cam is not None else None
        self.cx = float(cam[1][0, 2]) if cam is not None else None
        self.cam_h = 2.0 * float(cam[1][1, 2]) if cam is not None else None
        self._add_flow('ego', T_world_ego[:2, 3])
        if not duplicate:
            self.ego_hist.append((ts * 1e-9, T_world_ego[:2, 3].copy()))
            if len(self.ego_hist) > 5:
                self.ego_hist.pop(0)
            (t0, p0), (t1, p1) = self.ego_hist[0], self.ego_hist[-1]
            if c.queue_mode != 'off':
                self.ego_head.append((ts * 1e-9, T_world_ego[:2, 3].copy(),
                                      float(np.arctan2(T_world_ego[1, 0], T_world_ego[0, 0]))))
                self.ego_head = [e for e in self.ego_head if ts * 1e-9 - e[0] <= 1.5]
            self.v_ego = (p1 - p0) / (t1 - t0) if t1 - t0 > 1e-3 else np.zeros(2)
        Rwe = T_world_ego[:3, :3]
        cam_w = None
        if cam is not None:   # camera centre in the world frame (for the depth-scale nuisance)
            Rc, tc = cam[0][:3, :3], cam[0][:3, 3]
            cam_w = transform(T_world_ego, -Rc.T @ tc)[0]
        self.cam_w = cam_w
        Z, Rs, cls_d, sc, boxes, riders, roads, flows = [], [], [], [], [], [], [], []
        report_scales = []
        orig = []          # index in `dets` of each kept detection
        self._descriptors = []
        self._step_n += 1
        cand_sub = []      # cand_mode: rider Scooter boxes below low_score (never enter the tracker)
        if not duplicate:  # a repeated image carries no new information
            for k, d in enumerate(dets):
                cls, p_ego, score = d[:3]
                if score < c.low_score:
                    if (c.cand_mode and cls == 'Scooter' and score >= c.cand_min_score and len(d) > 5 and d[5]
                            and d[4] is not None):
                        cand_sub.append(self._cand_entry(k, d, T_world_ego, cam))
                    continue
                orig.append(k)
                p_ego = np.asarray(p_ego, dtype=float)
                R_ego = np.asarray(d[3], dtype=float) if len(d) > 3 and d[3] is not None else self._meas_cov_ego(p_ego)
                Z.append(transform(T_world_ego, p_ego)[0])
                Rs.append(Rwe @ R_ego @ Rwe.T)
                report_scales.append((float(d[8]) if len(d) > 8 else 1., float(d[9]) if len(d) > 9 else 1.))
                cls_d.append(cls)
                sc.append(float(score))
                boxes.append(d[4] if len(d) > 4 else None)
                if c.reid:
                    self._descriptors.append(d[10] if len(d) > 10 else None)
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
        contested = set()

        self._trace_ctx = (ts, orig, sc, riders) if self.assoc_trace is not None else None

        pair_stage = {}

        def run(tidx, didx, mode, stage=''):
            self._stage = stage
            got = self._associate(tidx, didx, Z, Rs, cls_d, boxes, pred_boxes, mode)
            pairs.extend(got)
            if c.layer_trace:
                pair_stage.update({tr_di: stage or mode for tr_di in got})
            mt, md = {p[0] for p in got}, {p[1] for p in got}
            return [t for t in tidx if t not in mt], [d for d in didx if d not in md]

        if use_iou:
            rest_t, rest_high = run(all_t, high, 'iou', 'high_iou')
            if c.iou_first:
                first_cls = set(c.iou_first.split(','))
                first = [t for t in rest_t if t in confirmed and self.tracks[t].cls in first_cls]
                self._stage = 'low_iou_first'
                got = self._associate(first, low, Z, Rs, cls_d, boxes, pred_boxes, 'iou')
                keep = []
                for ti, di in got:
                    tr = self.tracks[ti]
                    if c.iou_first_min > 0 and _iou_matrix([pred_boxes[ti]], [boxes[di]])[0, 0] < c.iou_first_min:
                        continue
                    if c.iou_first_rider and bool(riders[di]) != (2 * tr.rider_n >= tr.meas_n):
                        continue
                    keep.append((ti, di))
                pairs.extend(keep)
                taken = {ti for ti, _ in keep}
                if c.iou_first_nobirth:
                    for ti in taken:
                        tr = self.tracks[ti]
                        for dj in high:
                            y = Z[dj] - tr.x[:3]
                            if cls_d[dj] == tr.cls and float(y @ np.linalg.solve(tr.P[:3, :3] + Rs[dj], y)) <= c.gate:
                                contested.add(dj)
                rest_t = [t for t in rest_t if t not in taken]
            rest_t, rest_high = run(rest_t, rest_high, 'maha', 'high_maha')
            rest_conf = [t for t in rest_t if t in confirmed]
            rest_conf, _ = run(rest_conf, [d for d in low if d not in {p[1] for p in pairs}], 'iou', 'low_iou')
            run(rest_conf, [d for d in low if d not in {p[1] for p in pairs}], 'maha', 'low_maha')
        else:
            rest_t, rest_high = run(all_t, high, 'maha')
            run([t for t in rest_t if t in confirmed], low, 'maha')
        if c.scooter_bridge and low and use_iou:
            # Last priority: never take a measurement from a confirmed track.
            # 55 px corresponds to a 1.63 m rider at about 31 m. A low
            # detection cannot create a track or follow a missed image.
            used_t = {i for i, _ in pairs}
            used_d = {j for _, j in pairs}
            tentative = [i for i, tr in enumerate(self.tracks)
                         if i not in used_t and tr.cls == 'Scooter' and tr.tsu == 0
                         and tr.hits < c.min_hits and tr.rider_n == tr.meas_n
                         and (tr.hits == 1 or c.scooter_bridge in ('chain', 'seed'))]
            weak = [j for j in low if j not in used_d and cls_d[j] == 'Scooter'
                    and (rider_memory is None or rider_memory.weak_ok(orig[j]))
                    and riders[j] and boxes[j] is not None and 0 < boxes[j][3]-boxes[j][1] <= 55]
            # Require both projected box overlap and a consistent 3D update.
            self._stage = 'bridge'
            for i, j in self._associate(tentative, weak, Z, Rs, cls_d, boxes, pred_boxes, 'maha'):
                if i in pred_boxes and _iou_matrix([pred_boxes[i]], [boxes[j]])[0, 0] >= c.iou_min:
                    pairs.append((i, j))
        if rider_memory is not None and not duplicate:
            pairs = rider_memory.associate(self.tracks, pairs, orig, T_ego_world)
        unmatched_high = [d for d in high if d not in {p[1] for p in pairs} and d not in contested]
        if c.scooter_bridge == 'seed' and not duplicate:
            used = {j for _, j in pairs}
            remaining = [j for j in low if j not in used and riders[j] and cls_d[j] == 'Scooter'
                         and (rider_memory is None or rider_memory.weak_ok(orig[j]))
                         and boxes[j] is not None and 0 < boxes[j][3]-boxes[j][1] <= 55]
            seeds = self._weak_births(ts, remaining, boxes)
            unmatched_high.extend(seeds)
            if rider_memory is not None:
                for di in seeds:
                    rider_memory.events.append(('seed', None, None, orig[di], list(boxes[di])))

        for ti, di in pairs:
            tr = self.tracks[ti]
            before_heading = Z[di]
            if c.heading_offset and cam_w is not None:
                Z[di] = self._heading_shift(tr, Z[di], cam_w)
            # Use the same pre-update velocity as _heading_shift. Never feed
            # these corrections back into association, activity or heading.
            z_report = Z[di]
            if heading_weights is not None and obs is not None:
                # Only the selected depth cues measure the near face. Keep the
                # full original heading correction for association and activity.
                z_report = before_heading + heading_weights[orig[di]] * (z_report-before_heading)
            if report_xyz is not None and report_xyz[orig[di]] is not None and obs is not None:
                z_report = transform(T_world_ego, np.asarray(report_xyz[orig[di]], float))[0]
                if c.heading_offset and cam_w is not None:
                    z_report = self._heading_shift(tr, z_report, cam_w)   # same velocity: the hold is unchanged
            exit_noise = None
            if (c.car_geometry and car_net_weights is not None and obs is not None and cam is not None
                    and tr.cls == cls_d[di] == 'Car' and boxes[di] is not None and tr.ibox
                    and self._same_view(tr.ibox[-1][4]) and sc[di] >= c.high_score
                    and self._occ_share(di, boxes) < .5):
                if c.car_geometry in ('exit_cov', 'borders') and tr.seen_full_width:
                    exit_noise = exit_covariance(z_report - cam_w, boxes[di], tr.ibox, tr.age,
                                                 round(2*self.cx), round(self.cam_h), c)
                enter = c.car_geometry in ('enter_only', 'borders', 'border_depth') and not tr.seen_full_width
                if enter or c.car_geometry in ('perspective', 'face', 'entry', 'all'):
                    z_report = car_center(z_report, boxes[di], tr.ibox, tr.x[3:5], tr.P[3:5, 3:5],
                                          cam[0] @ T_ego_world, cam[1], cam[2], car_net_weights[orig[di]], c)
            dz_alt = None
            if out_alt is not None:
                dz_alt = np.zeros(3) if out_alt[orig[di]] is None else Rwe @ np.asarray(out_alt[orig[di]], float)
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
                        tr.head_hold = None
                        tr.n_rej = 0
                    skip_3d = True
                else:
                    tr.n_rej = 0
            reset = skip_3d and tr.n_rej == 0
            R_update = Rs[di]
            if not skip_3d and c.robust_d2 > 0:
                y = Z[di] - tr.x[:3]
                d2 = float(y @ np.linalg.solve(tr.P[:3, :3] + Rs[di], y))
                if d2 > c.robust_d2 and tr.hits < c.min_hits:
                    tr.x = np.r_[Z[di], 0.0, 0.0]
                    tr.P = np.zeros((5, 5))
                    tr.P[:3, :3] = Rs[di]
                    tr.P[3:, 3:] = np.eye(2) * c.sig_v0 ** 2
                    tr.hist = []
                    tr.head_hold = None
                    reset = True
                elif d2 > c.robust_d2:
                    R_update = Rs[di] * (d2 / c.robust_d2)
            if reset:
                if dz_alt is not None:
                    tr.dx = np.r_[dz_alt, 0., 0.]
                if obs is not None:
                    cov = _report_covariance(Z[di], Rs[di], cam_w, *report_scales[di], up=Rwe[:, 2])
                    tr.report = _FrameEstimate.from_capture(tr, lag, cov)
            elif not skip_3d:
                if dz_alt is not None:
                    dx = np.zeros(5) if tr.dx is None else tr.dx
                    S = tr.P[:3, :3] + R_update
                    K = np.linalg.solve(S, tr.P[:3, :]).T          # the gain _update is about to use
                    tr.dx = dx + K @ (dz_alt - dx[:3])
                self._update(tr, Z[di], R_update)
                if obs is not None:
                    cov = _report_covariance(Z[di], R_update, cam_w, *report_scales[di], up=Rwe[:, 2])
                    if exit_noise is not None:
                        cov = cov + exit_noise
                    if c.exit_width_n:
                        z_report = self._exit_center(tr, z_report, boxes[di], cam, T_ego_world)
                    if (grid_frame is not None and tr.cls == cls_d[di] == 'Car' and tr.active
                            and (c.moving_grid or (tr.ibox and self._same_view(tr.ibox[-1][4])))):
                        z_report, cov = grid_frame.correct(orig[di], tr.report.grid_history, z_report, cov,
                                                          obs @ tr.report.x, T_world_ego)
                        if c.body_fit:
                            z_report = correct_body(grid_frame, orig[di], tr.report.body_history, z_report,
                                                    tr.x[3:], tr.P[3:, 3:], T_world_ego, c.body_fit)
                            if c.vehicle_shape:
                                z_report = refine_vehicle(grid_frame, orig[di], tr.report.vehicle,
                                                          z_report, T_world_ego, c.vehicle_shape)
                    self._update(tr.report, z_report, cov, obs)
            if out_shift is not None and not skip_3d and out_shift[orig[di]] is not None:
                tr.out_shift = (ts, Rwe @ np.asarray(out_shift[orig[di]], float), orig[di])
            if not skip_3d or tr.n_rej == 0:
                if rider_memory is not None:
                    rider_memory.learn(tr, orig[di])
                if c.report_motion_n and tr.report is not None:
                    tr.report.remember(tr.age, ts, c.report_motion_n)
                self._push_hist(tr, ts, Z[di], Rs[di], cam_w)
            if c.layer_trace:
                pr = priors.get(tr.uid, (np.full(3, np.nan), np.nan, np.full((3, 3), np.nan), -1))
                self.layer_log.append(dict(kind='update', uid=tr.uid, det=orig[di], prior=pr[0], prior_sig=pr[1],
                                           pcov=pr[2], rcov=Rew @ R_update @ Rew.T, gap=pr[3],
                                           inflated=int(R_update is not Rs[di]),
                                           meas=ego(before_heading), meas_used=ego(Z[di]), post=ego(tr.x[:3]),
                                           vel=Rwe.T[:2, :2] @ tr.x[3:5], skip=int(skip_3d), reset=int(reset),
                                           hits=tr.hits, stage=pair_stage.get((ti, di), 'other')))
            if c.reid and not skip_3d and sc[di] >= c.high_score:
                update_descriptor(tr, self._descriptors[di])
            tr.meas_n += 1
            tr.rider_n += int(riders[di])
            tr.road_hist.append(roads[di])
            if kerb_in is not None and kerb_in[orig[di]] is not None:
                tr.kerb_in.append(kerb_in[orig[di]])
                if len(tr.kerb_in) > 10:
                    tr.kerb_in.pop(0)
            if kerb_sides is not None and kerb_sides[orig[di]] is not None:
                tr.kerb_hist.append(self._outer_sidewalk(Z[di], kerb_sides[orig[di]], T_ego_world))
                if len(tr.kerb_hist) > 10:
                    tr.kerb_hist.pop(0)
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
            tr.last_hit_age = tr.age
            if use_iou and boxes[di] is not None:
                self._set_box(tr, boxes[di], cam, T_ego_world)
                self._push_ibox(tr, ts, boxes[di], T_world_ego, self._occ_share(di, boxes))
        updated = {ti for ti, _ in pairs}
        for i, tr in enumerate(self.tracks):
            if i not in updated and not duplicate:
                tr.tsu += 1
        keep = [t for t in self.tracks if t.tsu <= (c.max_age if t.hits >= c.min_hits else c.tentative_max_age)]
        if c.layer_trace:
            kept = {t.uid for t in keep}
            self.layer_log.extend(dict(kind='gate', uid=t.uid, gate='deleted', gate_hits=t.hits, gate_tsu=t.tsu)
                                  for t in self.tracks if t.uid not in kept)
        self.tracks = keep
        for di in unmatched_high:
            tr = Track(Z[di], Rs[di], cls_d[di], sc[di], c.sig_v0)
            if out_alt is not None and out_alt[orig[di]] is not None:
                tr.dx = np.r_[Rwe @ np.asarray(out_alt[orig[di]], float), 0., 0.]
            if c.layer_trace:
                self.layer_log.append(dict(kind='birth', uid=tr.uid, det=orig[di], prior=np.full(3, np.nan),
                                           prior_sig=np.nan, meas=ego(Z[di]), meas_used=ego(Z[di]),
                                           post=ego(Z[di]), vel=np.zeros(2), skip=0, reset=0, hits=1))
            if rider_memory is not None:
                rider_memory.learn(tr, orig[di])
            if c.reid:
                update_descriptor(tr, self._descriptors[di])
            if obs is not None:
                cov = _report_covariance(Z[di], Rs[di], cam_w, *report_scales[di], up=Rwe[:, 2])
                tr.report = _FrameEstimate.from_capture(tr, lag, cov)
                if c.report_motion_n:
                    tr.report.remember(tr.age, ts, c.report_motion_n)
            self._push_hist(tr, ts, Z[di], Rs[di], cam_w)
            tr.meas_n, tr.rider_n = 1, int(riders[di])
            tr.road_hist = [roads[di]]
            tr.kerb_in = [kerb_in[orig[di]]] if kerb_in is not None and kerb_in[orig[di]] is not None else []
            if kerb_sides is not None and kerb_sides[orig[di]] is not None:
                tr.kerb_hist = [self._outer_sidewalk(Z[di], kerb_sides[orig[di]], T_ego_world)]
            tr.aspect_hist = [self._aspect(boxes[di])] if boxes[di] is not None else []
            tr.flow_hist = [flows[di]] if flows[di] is not None else []
            tr.rider_hist = [bool(riders[di])] if c.rider_window > 0 else []
            if use_iou and boxes[di] is not None:
                self._set_box(tr, boxes[di], cam, T_ego_world)
                self._push_ibox(tr, ts, boxes[di], T_world_ego, self._occ_share(di, boxes))
            self.tracks.append(tr)

        if c.cand_mode and not duplicate:
            self._cand_step(ts, dets, orig, pairs, unmatched_high, low, boxes, riders, cls_d, sub=cand_sub,
                            T_world_ego=T_world_ego, cam=cam, cam_w=cam_w, kerb_in=kerb_in, kerb_sides=kerb_sides,
                            obs=obs, lag=lag if obs is not None else 0.0, report_scales=report_scales, Z=Z, Rs=Rs)

        if c.split_reversal_k > 0:
            for tr in self.tracks:
                tr.vel_hist.append(tr.x[3:5].copy())
                if len(tr.vel_hist) > c.split_reversal_k + 1:
                    tr.vel_hist.pop(0)
        for tr in self.tracks:     # moving, active tracks extend the traffic-flow map
            if tr.active and tr.tsu == 0 and np.hypot(tr.x[3], tr.x[4]) >= c.flow_min_speed:
                self._add_flow(tr.uid, tr.x[:2])
        if c.queue_mode != 'off' and not duplicate:
            self._add_traffic(ts * 1e-9)
        T_ego_world_out = inv_T(out_pose) if out_pose is not None else T_ego_world
        dt_out = 0.0 if out_ts_ns is None else (int(out_ts_ns) - ts) * 1e-9
        out = []
        self.shift_log = []
        flags = self._img_flags()
        for tr in self.tracks:
            if flags and tr.tsu == 0:
                tr.img_state = self.image_motion(tr)
                tr.moved_img |= tr.img_state == 'moving'
                if (c.queue_memory and not duplicate and not tr.moved_img and tr.active
                        and tr.cls == 'Car' and tr.out_id is not None and self._radial_motion(tr)):
                    tr.moved_img = True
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
        gate = (lambda tr, why: self.layer_log.append(dict(kind='gate', uid=tr.uid, gate=why, gate_hits=tr.hits,
                                                          gate_tsu=tr.tsu, act_by=tr.act_by if tr.active else 'queue'))) \
            if c.layer_trace else (lambda tr, why: None)
        for tr in self.tracks:
            if tr.hits < c.min_hits:
                gate(tr, 'tentative')
                continue
            adjustment = rider_memory.offsets.get(tr) if rider_memory is not None and not duplicate else None
            if (tr.tsu > c.coast_output and adjustment is None
                    and not (c.coast_static > 0 and tr.tsu <= c.coast_static and self._coast_ok(tr))):
                gate(tr, 'missed')
                continue
            if tr.tsu == 0:
                tr.last_out = False
            if tr.weak_born and 'frame' in c.cand_release.split(','):
                tr.active = False
            if c.activity_gate and not tr.active:
                amr = c.act_max_range_car if (c.act_max_range_car > 0 and tr.cls == 'Car') else c.act_max_range
                if amr > 0:
                    pe = transform(T_ego_world, tr.x[:3])[0]
                    if np.hypot(pe[0], pe[1]) > amr:
                        if tr.out_gate == 0:
                            tr.out_gate = 1
                        gate(tr, 'act_range')
                        continue
                    if c.gate_vel_sig > 0 and tr.out_gate == 1:
                        tr.out_gate = 2     # first frame back inside: far-range velocity evidence -> fresh prior
                        if c.gate_vel_zero:
                            tr.x[3:5] = 0.0
                            if tr.dx is not None:
                                tr.dx[3:5] = 0.0
                            tr.P[3:5, :] = 0.0
                            tr.P[:, 3:5] = 0.0
                            tr.P[3:5, 3:5] = np.eye(2) * c.gate_vel_sig ** 2
                        else:
                            tr.P[3:5, 3:5] += np.eye(2) * c.gate_vel_sig ** 2
                tr.active = self._is_active(tr)
                if not tr.active and not self._queued(tr, ts * 1e-9):
                    if c.layer_trace:
                        gate(tr, 'inactive:' + self._inactive_why(tr))
                    continue
            if 'hold' in flags and tr.img_state == 'static' and not tr.moved_img and tr.act_by != 'xwait':
                gate(tr, 'img_hold')
                continue          # static camera: confidently still and never seen moving -> parked-like, no output
            if fhold and tr.uid in flow_still and not tr.moved_flow and tr.act_by != 'rider_lane':
                gate(tr, 'flow_hold')
                continue          # moving ego: the flow says still and has never seen it move (activated by a velocity
                                  # spike before enough flow samples existed) -> no output while that holds
            pw = tr.x[:3] + np.r_[tr.x[3:5], 0.0] * dt_out
            p = transform(T_ego_world_out, pw)[0]
            mor = c.max_out_range_car if (c.max_out_range_car > 0 and tr.cls == 'Car') else c.max_out_range
            if mor > 0 and np.hypot(p[0], p[1]) > mor:
                gate(tr, 'out_range')
                continue          # keep tracking, but do not output (and do not fix id / class yet)
            if tr.report is not None:
                xyz = tr.report.x[:3]
                if (c.car_geometry in ('exit_depth', 'border_depth') and car_net_weights is not None
                        and tr.cls == 'Car' and tr.ibox and tr.tsu == 0 and cam is not None):
                    xyz = exit_depth(tr.report, tr.ibox[-1], ts, cam[0] @ T_ego_world,
                                     round(2*self.cx), c, fresh=not duplicate)
                if c.report_step_limit:
                    # Budget one initial velocity standard deviation times dt.
                    arm = c.report_step_limit == 1 or tr.hits == c.min_hits or tr.tsu > 0
                    if arm and c.report_step_limit == 3:
                        arm = self._partial_box(tr)
                    xyz = tr.report.release_position(tr.age, ts, c.sig_v0, arm_next=arm)
                p = transform(T_ego_world_out, xyz)[0]
            if adjustment is not None:
                p = p + T_ego_world_out[:3, :3] @ Rwe @ adjustment
            if tr.out_id is not None and c.split_reversal_k > 0 and self._reversed(tr):
                tr.out_id = None          # heading reversal: report under a new ID from this frame on
                tr.vel_hist = tr.vel_hist[-1:]
            if tr.out_id is None:
                tr.out_cls = max(tr.votes, key=tr.votes.get)
                tr.out_id = str(self.next_id)
                self.next_id += 1
            if tr.dx is not None and tr.report is None and np.any(tr.dx):
                p = p + T_ego_world_out[:3, :3] @ (tr.dx[:3] + np.r_[tr.dx[3:5], 0.] * dt_out)
            if tr.tsu == 0 and tr.out_shift is not None and tr.out_shift[0] == ts and not duplicate:
                shift = T_ego_world_out[:3, :3] @ tr.out_shift[1]
                p = p + shift
                self.shift_log.append((tr.out_shift[2], tr.out_id, shift))
            out.append((tr.out_id, tr.out_cls, float(p[0]), float(p[1]), float(p[2])))
            gate(tr, 'out')
            if c.layer_trace:
                self.layer_log.append(dict(kind='output', uid=tr.uid, out_id=tr.out_id, cls=tr.out_cls,
                                           out=np.asarray(p, float).copy(), tsu=tr.tsu,
                                           state=transform(T_ego_world, tr.x[:3])[0]))
            if tr.tsu == 0:
                tr.last_out = True
        return out

    def _cand_entry(self, k, d, T_world_ego, cam):
        """One candidate exposure from detection k of `dets` (same conversions as the tracker's own inputs)."""
        c = self.cfg
        p_ego = np.asarray(d[1], dtype=float)
        R_ego = np.asarray(d[3], dtype=float) if len(d) > 3 and d[3] is not None else self._meas_cov_ego(p_ego)
        Rwe = T_world_ego[:3, :3]
        fl = d[7] if len(d) > 7 else None
        if fl is not None and cam is not None:
            r_par, r_perp, plx, fdt = fl[:4]
            if c.flow_zfused and len(fl) > 5 and np.isfinite(fl[4]) and np.isfinite(fl[5]) and fl[5] > 0.5:
                plx2 = plx * fl[4] / fl[5]
                r_par, plx = r_par + plx - plx2, plx2
            zcam = float((cam[0][:3, :3] @ p_ego + cam[0][:3, 3])[2])
            rho = r_par / plx if plx >= c.flow_plx_min else np.nan
            band = tuple(fl[7]) if len(fl) > 7 else (np.nan, np.nan, np.nan)
            fl = (rho, r_perp * zcam / float(cam[1][0, 0]) / max(fdt, 1e-3),
                  float(fl[6]) if len(fl) > 6 else np.nan) + band
        return dict(k=k, z=transform(T_world_ego, p_ego)[0], R=Rwe @ R_ego @ Rwe.T, score=float(d[2]),
                    box=tuple(float(v) for v in d[4]), road=float(d[6]) if len(d) > 6 else 0.0, flow=fl,
                    scale=(float(d[8]) if len(d) > 8 else 1., float(d[9]) if len(d) > 9 else 1.))

    def _cand_pred(self, chain, ts):
        """Image box of a chain predicted at ts from its last two exposures (constant image velocity)."""
        b = np.asarray(chain[-1]['box'], float)
        if len(chain) >= 2:
            dt0 = (chain[-1]['ts'] - chain[-2]['ts']) * 1e-9
            if dt0 > 1e-3:
                b = b + (b - np.asarray(chain[-2]['box'], float)) * ((ts - chain[-1]['ts']) * 1e-9 / dt0)
        return b

    def _cand_link(self, ts, boxes):
        """One-to-one links {box index: chain index} against the open chains' predictions."""
        c = self.cfg
        if not self._cands or not boxes:
            return {}
        preds = [self._cand_pred(ch, ts) for ch in self._cands]
        ov = _iou_matrix(preds, boxes)
        for a, pb in enumerate(preds):
            for j, q in enumerate(boxes):
                hr = (q[3] - q[1]) / max(pb[3] - pb[1], 1.0)
                if not (1.0 / c.cand_hratio <= hr <= c.cand_hratio):
                    ov[a, j] = 0.0
        cost = np.where(ov >= c.cand_iou, 1.0 - ov, 9.0)
        r, cc = linear_sum_assignment(cost)
        return {int(j): int(a) for a, j in zip(r, cc) if cost[a, j] < 9.0}

    def _cand_track(self, chain):
        """A track filtered through the chain's own exposures, oldest first (no output for past frames)."""
        c = self.cfg
        e0 = chain[0]
        tr = Track(e0['z'], e0['R'], 'Scooter', e0['score'], c.sig_v0)
        tr.meas_n = tr.rider_n = 0
        tr.votes = {'Scooter': 0.0}
        tr.hits = 0
        prev = None
        for e in chain:
            if prev is not None:
                dt = (e['ts'] - prev['ts']) * 1e-9
                if dt > 0:
                    F, Q = self._F_Q(dt, 'Scooter')
                    tr.x = F @ tr.x
                    tr.P = F @ tr.P @ F.T + Q
                self._update(tr, e['z'], e['R'])
            self._push_hist(tr, e['ts'], e['z'], e['R'], e['cam_w'])
            tr.meas_n += 1
            tr.rider_n += 1
            tr.road_hist = (tr.road_hist + [e['road']])[-10:]
            if e['kerb_in'] is not None:
                tr.kerb_in = (tr.kerb_in + [e['kerb_in']])[-10:]
            if e['kerb_out'] is not None:
                tr.kerb_hist = (tr.kerb_hist + [e['kerb_out']])[-10:]
            if e['flow'] is not None:
                tr.flow_hist = (tr.flow_hist + [e['flow']])[-c.flow_n:]
            tr.aspect_hist = (tr.aspect_hist + [self._aspect(e['box'])])[-10:]
            if c.rider_window > 0:
                tr.rider_hist = (tr.rider_hist + [True])[-c.rider_window:]
            tr.votes['Scooter'] += e['score']
            tr.hits += 1
            prev = e
        tr.weak_born = True
        tr.age = self._step_n - e0['step'] + 1
        tr.last_hit_age = tr.age
        tr.tsu = 0
        return tr

    def _cand_step(self, ts, dets, orig, pairs, births, low, boxes, riders, cls_d, *, sub, T_world_ego, cam, cam_w,
                   kerb_in, kerb_sides, obs, lag, report_scales, Z, Rs):
        """cand_mode: extend the candidate chains with this frame's free weak rider boxes; promote or hand over."""
        c = self.cfg
        modes = c.cand_mode.split(',')
        T_ego_world = inv_T(T_world_ego)
        used_d = {j for _, j in pairs}
        taken = [boxes[j] for j in list(used_d) + list(births) if boxes[j] is not None]
        for tr in self.tracks:     # coasting confirmed tracks keep their predicted box
            if tr.tsu > 0 and tr.hits >= c.min_hits and tr.pred_box is not None:
                taken.append(tr.pred_box)
        pool = [self._cand_entry(orig[j], dets[orig[j]], T_world_ego, cam) for j in low
                if j not in used_d and cls_d[j] == 'Scooter' and riders[j] and boxes[j] is not None
                and sc_ok(dets[orig[j]][2], c)] + list(sub)
        if taken and pool:
            ov = _iou_matrix([e['box'] for e in pool], taken).max(1)
            pool = [e for e, o in zip(pool, ov) if o < c.cand_iou]
        for e in pool:
            e.update(ts=ts, step=self._step_n, cam_w=cam_w,
                     kerb_in=kerb_in[e['k']] if kerb_in is not None else None,
                     kerb_out=(self._outer_sidewalk(e['z'], kerb_sides[e['k']], T_ego_world)
                               if kerb_sides is not None and kerb_sides[e['k']] is not None else None))
        self._cands = [ch for ch in self._cands if (ts - ch[-1]['ts']) * 1e-9 <= c.cand_gap_s]
        # 'inherit': a rider birth of this frame that continues a chain starts from the chain
        if 'inherit' in modes and births:
            born = {tr.uid: tr for tr in self.tracks if tr.hits == 1 and tr.age == 1}
            newb = [j for j in births if cls_d[j] == 'Scooter' and riders[j] and boxes[j] is not None]
            link = self._cand_link(ts, [boxes[j] for j in newb])
            done = set()
            for jj, a in link.items():
                j = newb[jj]
                tr_new = next((t for t in self.tracks if t.hits == 1 and t.age == 1 and t.box is not None
                               and tuple(t.box) == tuple(boxes[j])), None)
                if tr_new is None:
                    continue
                e = self._cand_entry(orig[j], dets[orig[j]], T_world_ego, cam)
                e.update(ts=ts, step=self._step_n, cam_w=cam_w,
                         kerb_in=kerb_in[e['k']] if kerb_in is not None else None,
                         kerb_out=(self._outer_sidewalk(e['z'], kerb_sides[e['k']], T_ego_world)
                                   if kerb_sides is not None and kerb_sides[e['k']] is not None else None))
                tr = self._cand_track(self._cands[a] + [e])
                self._cand_finish(tr, e, boxes[j], cam, T_ego_world, T_world_ego, obs, lag, Rs[j], report_scales[j],
                                  'inherit')
                self.tracks[self.tracks.index(tr_new)] = tr
                done.add(a)
            self._cands = [ch for a, ch in enumerate(self._cands) if a not in done]
        link = self._cand_link(ts, [e['box'] for e in pool])
        new = []
        for j, e in enumerate(pool):
            a = link.get(j)
            ch = (self._cands[a] if a is not None else []) + [e]
            if a is not None:
                self._cands[a] = None
            if 'promote' in modes and len(ch) >= c.cand_n:
                tr = self._cand_track(ch)
                self._cand_finish(tr, e, e['box'], cam, T_ego_world, T_world_ego, obs, lag, e['R'], e['scale'],
                                  'promote')
                self.tracks.append(tr)
            else:
                new.append(ch)
        self._cands = [ch for ch in self._cands if ch is not None] + new
        if c.layer_trace:
            for ch in self._cands:
                if ch[-1]['ts'] == ts:
                    self.layer_log.append(dict(kind='cand', uid=-ch[0]['step'] * 1000 - ch[0]['k'], det=ch[-1]['k'],
                                               cand_n=len(ch)))

    def _cand_finish(self, tr, e, box, cam, T_ego_world, T_world_ego, obs, lag, R, scale, how):
        if self.cfg.assoc == 'iou' and cam is not None:
            self._set_box(tr, box, cam, T_ego_world)
        if obs is not None:
            cov = _report_covariance(e['z'], R, self.cam_w, *scale, up=T_world_ego[:3, 2])
            tr.report = _FrameEstimate.from_capture(tr, lag, cov)
        if self.cfg.layer_trace:
            self.layer_log.append(dict(kind='birth', uid=tr.uid, det=e['k'], prior=np.full(3, np.nan), prior_sig=np.nan,
                                       meas=transform(T_ego_world, e['z'])[0], meas_used=transform(T_ego_world, e['z'])[0],
                                       post=transform(T_ego_world, tr.x[:3])[0], vel=T_world_ego[:2, :2].T @ tr.x[3:5],
                                       skip=0, reset=0, hits=tr.hits, stage='cand_' + how))

    def _weak_births(self, ts, indices, boxes):
        """Permit a new tentative ID only after consistent weak rider observations.

        The three observations are evidence for birth, never backfilled hits.
        Ambiguous overlaps break the chain. The ordinary release rules still apply.
        """
        current = []
        births = []
        prev = [p for p in self._weak_history if 0 < ts-p[-1][0] <= 250_000_000]
        overlaps = _iou_matrix([p[-1][1] for p in prev], [boxes[j] for j in indices]) >= .25
        for k, j in enumerate(indices):
            b = boxes[j]
            links = np.flatnonzero(overlaps[:, k])
            history = []
            if len(links) == 1 and overlaps[links[0]].sum() == 1:
                history = prev[links[0]][-2:]
            history = history + [(ts, b)]
            if len(history) == 3:
                left, top, right, bottom = np.asarray([pair[1] for pair in history]).T
                width, height = right-left, bottom-top
                centre = (left+right)*.5
                # At least half a box of lateral travel or a 10% scale change,
                # with no direction reversal in the supporting cue.
                def trend(values, delta):
                    a, b = np.diff(values)
                    return a*b >= 0 and abs(a+b) >= delta
                if (np.max(height) <= 1.3*np.min(height) and np.all(width < .8*height)
                        and (trend(centre, .5*np.median(width)) or trend(height, .1*np.median(height)))):
                    births.append(j)
                    continue
            current.append(history)
        self._weak_history = current
        return births

    def _reversed(self, tr):
        """Heading now differs by more than split_reversal_deg from k frames ago, both at speed."""
        c = self.cfg
        if len(tr.vel_hist) <= c.split_reversal_k or tr.hits < c.split_reversal_min_hits:
            return False
        v0, v1 = tr.vel_hist[0], tr.vel_hist[-1]
        s0, s1 = float(np.hypot(*v0)), float(np.hypot(*v1))
        if min(s0, s1) < c.split_reversal_v:
            return False
        cosang = float(v0 @ v1) / (s0 * s1)
        return cosang < np.cos(np.radians(c.split_reversal_deg))

    def _partial_box(self, tr):
        """Check the last actual box, never a projection advanced during a miss."""
        if tr.box is None or self.cx is None:
            return False
        left, _, right, _ = tr.box
        if min(left, 2. * self.cx - right) <= 3.:  # same crop margin as _exit_center
            return True
        # Normalise width by height to discount depth changes. Under half
        # the recent median suggests that most of the silhouette is hidden.
        history = tr.aspect_hist[:-1]
        return len(history) >= 3 and self._aspect(tr.box) < .5 * np.median(history)

    def _exit_center(self, tr, z, box, cam, T_ego_world):
        """Correct a one-sided crop on an exiting track without changing measured depth or associations."""
        c = self.cfg
        n = c.exit_width_n
        if not (n and tr.active and tr.out_id is not None and box is not None and cam is not None and tr.ibox):
            return z
        left, top, right, bottom = box
        W, H_img = 2. * self.cx, self.cam_h
        edge = 3.  # same truncation margin as the two-edge motion test (pixels)
        clipped_left, clipped_right = left <= edge, right >= W - edge
        if clipped_left == clipped_right or min(top, H_img-bottom) <= edge:
            return z
        side = -1 if clipped_left else 1
        refs = []
        for s in reversed(tr.ibox):
            if not self._same_view(s[4]):
                return z
            if min(s[5], W-s[6]) > edge and s[3] > .2:
                refs.append(s)
                if len(refs) == n:
                    break
        if len(refs) < n or tr.age - refs[0][8] > c.exit_age or refs[0][8] - refs[-1][8] > c.exit_age:
            return z
        if side * (refs[0][1] - refs[-1][1]) <= 0:
            return z  # do not change an entering or stationary vehicle
        # The primary state already includes the current observation. The visible
        # inner edge remains useful, even though the box midpoint is pulled inwards.
        T_cw = cam[0] @ T_ego_world
        depth = float(T_cw[2, :3] @ tr.x[:3] + T_cw[2, 3])
        if depth <= .2:
            return z
        width = float(np.median([(s[6]-s[5])*s[3] for s in refs])) / depth
        missing = width - (right-left)
        if missing <= 0:
            return z
        uv, z_cam = self._project(cam, z, T_ego_world)
        if uv is None:
            return z
        # Shift in distorted image coordinates; undistort both endpoints before
        # back-projection. The reported centre may legitimately leave the FOV.
        pixels = np.array([uv, uv + [side*.5*missing, 0.]], float)
        rays = cv2.undistortPoints(pixels[:, None, :], cam[1], cam[2])[:, 0, :]
        return z + T_cw[:2, :3].T @ (z_cam * (rays[1]-rays[0]))

    def _same_view(self, previous):
        T = self.T_we
        dR = previous[:3, :3].T @ T[:3, :3]
        angle = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        dist = np.linalg.norm(previous[:3, 3] - T[:3, 3])
        return dist <= self.cfg.img_pose_tol[0] and angle <= self.cfg.img_pose_tol[1]

    def _coast_ok(self, tr):
        """Static-camera coasting: active, output at its last measured frame, camera unmoved since its last box,
        predicted box inside the image by coast_margin."""
        c = self.cfg
        if not (tr.active and tr.last_out and tr.pred_box is not None and tr.ibox and self.cx is not None):
            return False
        if c.coast_rms > 0:
            # tsu counts distinct images. Age counts every released frame, even
            # when the camera repeats the last image during an occlusion.
            if tr.age - tr.last_hit_age > c.coast_static:
                return False
            P = tr.P if tr.report is None else tr.report.P
            if not (0 <= np.trace(P[:3, :3]) <= c.coast_rms ** 2):
                return False
        if not self._same_view(tr.ibox[-1][4]):
            return False
        x1, y1, x2, y2 = tr.pred_box
        m = c.coast_margin
        return x1 >= m and y1 >= (m if c.coast_rms > 0 else 0) and x2 <= 2.0 * self.cx - m and y2 <= self.cam_h - m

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
                if c.rider_bypass_v > 0 and c.activity == 'kf' and self._is_moving(tr):
                    v = tr.x[3:5]
                    if c.ego_radial_kappa > 0 and self.cam_w is not None:
                        v = self._discount_radial(tr, v)
                    fl = self._flow_motion(tr) if c.flow_mode != 'off' else None
                    if (np.linalg.norm(v) >= c.rider_bypass_v and fl is not None and fl[1] is not None
                            and np.hypot(fl[0], fl[1]) >= c.flow_move_v):
                        return 'kf_norider'
                return False            # a scooter without a rider is parked
            if (c.rider_release > 0 and tr.rider_n >= c.rider_release * max(tr.meas_n, 1) and tr.aspect_hist
                    and float(np.median(tr.aspect_hist)) < (c.cand_aspect if tr.weak_born and c.cand_aspect > 0
                                                            else c.rider_release_aspect)
                    and not (c.rider_kerb > 0 and tr.kerb_hist
                             and float(np.mean(tr.kerb_hist[-c.rider_kerb_n:])) >= c.rider_kerb)
                    and not (c.rider_kerb_line and tr.kerb_in
                             and float(np.median(tr.kerb_in[-c.rider_kerb_n:])) < c.rider_kerb_margin)):
                if not (tr.weak_born and (('kerb' in c.cand_release.split(',') and not tr.kerb_in)
                                          or 'nolane' in c.cand_release.split(','))):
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

    def _inactive_why(self, tr):
        """Diagnostics only (no state change): the first activity / queue condition that failed, as text."""
        c = self.cfg
        why = []
        if c.scooter_road_min > 0 and tr.cls == 'Scooter' and tr.road_hist and float(np.mean(tr.road_hist)) < c.scooter_road_min:
            return 'road'
        if c.rider_mode != 'off' and tr.cls == 'Scooter':
            if c.rider_window > 0:
                has_rider = sum(tr.rider_hist) >= c.rider_min_ratio * max(len(tr.rider_hist), 1)
            else:
                has_rider = tr.rider_n >= c.rider_min_ratio * max(tr.meas_n, 1)
            if not has_rider:
                return 'no_rider'
            if c.rider_release > 0:
                if tr.rider_n < c.rider_release * max(tr.meas_n, 1):
                    why.append('rel_ratio')
                elif not tr.aspect_hist or float(np.median(tr.aspect_hist)) >= c.rider_release_aspect:
                    why.append('rel_aspect')
                elif c.rider_kerb_line and tr.kerb_in and float(np.median(tr.kerb_in[-c.rider_kerb_n:])) < c.rider_kerb_margin:
                    why.append('rel_kerb')
                else:
                    why.append('rel_other')
        fl = self._flow_motion(tr) if c.flow_mode != 'off' else None
        v = tr.x[3:5]
        if c.ego_radial_kappa > 0 and self.cam_w is not None:
            v = self._discount_radial(tr, v)
        m2 = float(v @ np.linalg.solve(tr.P[3:5, 3:5], v))
        if np.linalg.norm(v) < c.v_active:
            why.append('slow')
        elif m2 < c.activity_chi2:
            why.append('uncertain')
        elif fl is not None and fl[1] is not None and np.hypot(fl[0], fl[1]) < c.flow_move_v:
            why.append('flow_veto')
        elif fl is None and c.flow_defer:
            why.append('flow_defer')
        else:
            why.append('other')
        if c.queue_mode != 'off' and tr.cls == 'Car':
            pe = self.T_we[:3, :3].T @ (np.r_[tr.x[:2], self.T_we[2, 3]] - self.T_we[:3, 3])
            if tr.hits < c.queue_min_hits:
                why.append('q_hits')
            elif float(np.hypot(tr.x[3], tr.x[4])) > c.queue_max_v:
                why.append('q_speed')
            elif c.queue_max_range > 0 and np.hypot(pe[0], pe[1]) > c.queue_max_range:
                why.append('q_range')
            else:
                why.append('q_lane')
        return ','.join(why)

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
        sig_v = float(np.sqrt(np.trace(tr.P[3:5, 3:5])))
        ray = np.asarray(z, float) - cam_w
        rh = ray[:2] / max(np.linalg.norm(ray[:2]), 1e-6)
        off_end, half = c.off_end.get(tr.cls, 0.0), c.half_width.get(tr.cls, 0.0)
        if c.heading_soft and tr.cls in c.heading_soft_cls.split(','):
            if sp > 1e-6:
                n = np.array([-v[1], v[0]]) / sp
                mu, sig = float(np.arctan2(v[1], v[0])), float(np.sqrt(max(n @ tr.P[3:5, 3:5] @ n, 0.))) / sp
            else:
                mu, sig = 0., np.inf
            if c.heading_hold > 0 and tr.cls in c.heading_hold_cls.split(','):
                hold = tr.head_hold
                sig_h = np.inf if hold is None else float(np.hypot(hold[1], np.linalg.norm(tr.x[:2] - hold[2])
                                                                   / c.heading_hold))
                if sig <= sig_h:
                    if np.isfinite(sig):
                        tr.head_hold = (mu, sig, tr.x[:2].copy())
                else:
                    mu, sig = hold[0], sig_h
            cos_p, sin_p = expected_abs_cos_sin(mu - np.arctan2(rh[1], rh[0]), min(sig, 50.))
            delta = off_end * cos_p + half * sin_p - off_end
            return z + delta * ray / max(np.linalg.norm(ray), 1e-6)
        if sp < c.heading_min_speed or sig_v > 0.5 * sp:
            hold = tr.head_hold if c.heading_hold > 0 and tr.cls in c.heading_hold_cls.split(',') else None
            if hold is None:
                return z
            heading, sig0, xy0 = hold
            # Heading change is bounded by the arc length over the minimum turning radius (1-sigma).
            sig = float(np.hypot(sig0, np.linalg.norm(tr.x[:2] - xy0) / c.heading_hold))
            cos_p, sin_p = expected_abs_cos_sin(heading - np.arctan2(rh[1], rh[0]), sig)
            delta = off_end * cos_p + half * sin_p - off_end
            return z + delta * ray / max(np.linalg.norm(ray), 1e-6)
        hd = v / sp
        if c.heading_hold > 0:
            # Small-angle std of the velocity direction; the gate keeps it below 0.5 rad.
            tr.head_hold = (float(np.arctan2(hd[1], hd[0])), sig_v / sp, tr.x[:2].copy())
        cos_p, sin_p = abs(float(hd @ rh)), abs(float(hd[0] * rh[1] - hd[1] * rh[0]))
        delta = off_end * cos_p + half * sin_p - off_end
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
        if self.cfg.car_geometry and min(x1, round(2*self.cx) - x2) > 3:
            tr.seen_full_width = True
        tr.ibox.append((ts * 1e-9, 0.5 * (x1 + x2), max(y2 - y1, 1.0), float(tr.box_z),
                        T_world_ego, x1, x2, occ, tr.age))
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

    def _radial_motion(self, tr):
        """Both dimensions must scale with inverse depth before a stop.

        A vehicle travelling straight at the camera has opposite edge velocities.
        Use the change of scale only to maintain an already released ID.
        """
        samples = tr.ibox[-self.cfg.img_move_n:]
        if len(samples) < self.cfg.img_min_n or not self._is_moving(tr):
            return False
        if any(not self._same_view(s[4]) or s[5] <= 3 or s[6] >= 2*self.cx-3 for s in samples):
            return False
        t = np.array([s[0] for s in samples])
        t -= t[0]
        if t[-1] <= 0 or t[-1] > 2. or np.max(np.diff(t)) > .35:
            return False
        z = np.array([s[3] for s in samples])
        dims = np.array([[s[6]-s[5], s[2]] for s in samples])
        if np.min(z) <= 1 or np.min(dims) < 12:
            return False
        dz = np.log(z[0]/z[-1])
        if abs(dz) < .08:
            return False
        for size in dims.T:
            fit = self._theil_sen(t, np.log(size), 1.5/np.median(size))
            if fit is None or abs(fit[0]) < 3*fit[1] or not .55 < fit[0]*t[-1]/dz < 1.65:
                return False
        return True

    def image_motion(self, tr):
        """'moving' | 'static' | None, using only samples taken from the current ego pose."""
        c = self.cfg
        if self.fx is None or not tr.ibox:
            return None
        same = []
        for smp in reversed(tr.ibox):
            if not self._same_view(smp[4]):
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

    def _add_traffic(self, now):
        """Record this frame's travel-lane samples (queue_mode) and drop those older than queue_age."""
        c = self.cfg
        for tr in self.tracks:
            if not (tr.active and tr.tsu == 0 and tr.last_out and tr.cls == 'Car'):
                continue
            v = tr.x[3:5]
            sp = float(np.hypot(v[0], v[1]))
            if sp < c.queue_src_v:
                continue
            fl = self._flow_motion(tr) if c.flow_mode != 'off' else None
            if fl is not None and fl[1] is not None and np.hypot(fl[0], fl[1]) < c.flow_move_v:
                continue          # the flow says this "moving" car follows the static background
            self.traffic.append((now, tr.x[:2].copy(), v / sp, tr.uid))
        if 'ego' in c.queue_mode.split(',') and float(np.linalg.norm(self.v_ego)) >= c.queue_src_v:
            h = self.T_we[:2, 0] / max(np.linalg.norm(self.T_we[:2, 0]), 1e-9)
            self.traffic.append((now, self.T_we[:2, 3].copy(), h, 'ego'))
        self.traffic = [s_ for s_ in self.traffic if now - s_[0] <= c.queue_age]

    def _queued(self, tr, now):
        """queue_mode: a confirmed, inactive car standing in a travel lane that moving traffic recently used."""
        c = self.cfg
        if c.queue_mode == 'off' or tr.cls != 'Car' or tr.hits < c.queue_min_hits:
            return False
        if float(np.hypot(tr.x[3], tr.x[4])) > c.queue_max_v:
            return False
        if c.queue_max_range > 0:
            pe = self.T_we[:3, :3].T @ (np.r_[tr.x[:2], self.T_we[2, 3]] - self.T_we[:3, 3])
            if np.hypot(pe[0], pe[1]) > c.queue_max_range:
                return False
        modes = c.queue_mode.split(',')
        if 'band' in modes and self._in_left_band(tr.x[:2]):
            tr.queue_n += 1
            return True
        if 'flow' not in modes or not self.traffic:
            return False
        q = tr.x[:2]
        count = {}
        for t_, xy, d, src in self.traffic:
            if src == tr.uid:
                continue
            r = q - xy
            if abs(float(r @ d)) <= c.queue_long and abs(float(r[0] * d[1] - r[1] * d[0])) <= c.queue_lat:
                count[src] = count.get(src, 0) + 1
        if any(n >= c.queue_min_src for n in count.values()):
            tr.queue_n += 1
            return True
        return False

    @staticmethod
    def _outer_sidewalk(z_world, sides, T_ego_world):
        """Sidewalk share on the side of the box away from the ego lane: image-left for an object left of the ego."""
        y = transform(T_ego_world, np.asarray(z_world, float))[0][1]
        left, right = sides
        return float(left if y > 0 else right)

    def _ego_curvature(self):
        """Path curvature (1/m, left positive) from the ego headings of the last ~1.5 s (causal)."""
        h = self.ego_head
        if len(h) < 2:
            return 0.0
        (t0, p0, y0), (t1, p1, y1) = h[0], h[-1]
        ds = float(np.linalg.norm(p1 - p0))
        if ds < 3.0:
            return 0.0
        dy = (y1 - y0 + np.pi) % (2 * np.pi) - np.pi
        return float(dy / ds)

    def _in_left_band(self, q):
        lo, hi = (float(v) for v in self.cfg.queue_band.split(':'))
        p = self.T_we[:3, :3].T @ (np.r_[q, self.T_we[2, 3]] - self.T_we[:3, 3])
        if p[0] <= 0.0:
            return False
        lat = p[1] - 0.5 * self._ego_curvature() * p[0] ** 2
        return lo <= lat <= hi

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
        got = self._associate_core(tidx, didx, Z, Rs, cls_d, boxes, pred_boxes, mode)
        if self.assoc_trace is not None and tidx and didx:
            self._log_stage(tidx, didx, Z, Rs, cls_d, boxes, pred_boxes, mode, got)
        return got

    def _log_stage(self, tidx, didx, Z, Rs, cls_d, boxes, pred_boxes, mode, got):
        """Diagnostics: every (track, detection) pair of this stage with IoU, 3D d2, class and the stage outcome."""
        ts, orig, sc, riders = self._trace_ctx
        chosen = dict(got)
        for ti in tidx:
            tr = self.tracks[ti]
            for di in didx:
                y = Z[di] - tr.x[:3]
                d2 = float(y @ np.linalg.solve(tr.P[:3, :3] + Rs[di], y))
                pb = pred_boxes.get(ti)
                iou = float(_iou_matrix([pb], [boxes[di]])[0, 0]) if pb is not None and boxes[di] is not None else np.nan
                if d2 > 50 and not (iou > 0):
                    continue
                self.assoc_trace.append(dict(
                    ts=ts, stage=self._stage or mode, uid=tr.uid, out_id=tr.out_id, t_cls=tr.cls, hits=tr.hits,
                    tsu=tr.tsu, det=orig[di], d_cls=cls_d[di], score=float(sc[di]), rider=int(riders[di]),
                    box=None if boxes[di] is None else [round(float(v), 1) for v in boxes[di]],
                    pred=None if pb is None else [round(float(v), 1) for v in pb],
                    iou=round(iou, 3), d2=round(d2, 2), lat=round(self._lat_innov(tr, Z[di]), 2),
                    chosen=int(chosen.get(ti) == di), track_matched=int(ti in chosen),
                    det_taken=int(di in chosen.values())))

    def _associate_core(self, tidx, didx, Z, Rs, cls_d, boxes, pred_boxes, mode):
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
            if c.contact_assoc > 0 and np.linalg.norm(self.v_ego) < 1.:
                _contact_costs(cost, [pred_boxes.get(i) for i in tidx], [boxes[j] for j in didx],
                               [self.tracks[i].hits >= c.min_hits and self.tracks[i].tsu == 0
                                for i in tidx], c.contact_assoc)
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
        if c.reid:
            reid_cost(cost, [self.tracks[i] for i in tidx], [self._descriptors[j] for j in didx],
                      mode, c.reid, car_veto=c.reid_car_veto)
        reacquire = c.reacq_gap > 0 and (mode == 'maha' or c.reacq_iou_dist > 0)
        inactive = c.maha_lat_inactive > 0 and mode == 'maha'

        def eligible(ti, di):
            tr = self.tracks[ti]
            return ((not c.reacq_range_ratio or self._range_ok(tr, Z[di]))
                    and (not reacquire or self._reacq_ok(tr, Z[di], mode))
                    and (not inactive or self._lat_ok_inactive(tr, Z[di])))

        finite = np.isfinite(cost)
        if c.gate_before_assignment and (reacquire or inactive or c.reacq_range_ratio):
            # Both solvers must see the same forbidden edges, including the
            # augmented assignment where a track can choose to stay unmatched.
            for i, j in zip(*finite.nonzero()):
                if not eligible(tidx[i], didx[j]):
                    cost[i, j] = np.inf
                    finite[i, j] = False
        if not finite.any():
            return []
        u = c.unmatched_iou if mode == 'iou' else c.unmatched_maha
        if u > 0:
            got = [(tidx[i], didx[j]) for i, j in _assign_with_unmatched(cost, u)]
        else:
            big = np.abs(cost[finite]).max() + 1e6
            r, k = linear_sum_assignment(np.where(finite, cost, big))
            got = [(tidx[i], didx[j]) for i, j in zip(r, k) if finite[i, j]]
        if not c.gate_before_assignment and (reacquire or inactive):
            got = [p for p in got if eligible(*p)]
        return got

    def _range_ok(self, tr, z):
        """Bound range mismatch even when the far observation has very large ray variance."""
        c = self.cfg
        if not c.reacq_range_ratio or tr.tsu == 0 or tr.hits < c.min_hits or self.cam_w is None:
            return True
        # Both points must be relative to the camera, not the sequence origin.
        r = np.linalg.norm(tr.x[:2] - self.cam_w[:2])
        s = np.linalg.norm(np.asarray(z)[:2] - self.cam_w[:2])
        return abs(r - s) <= max(c.reacq_iou_dist, c.reacq_range_ratio * min(r, s))

    def _lat_innov(self, tr, z):
        """Innovation of z against the track state across the horizontal camera ray (m)."""
        y = np.asarray(z, float) - tr.x[:3]
        cam = self.cam_w if self.cam_w is not None else np.zeros(3)
        ray = tr.x[:3] - cam
        ray[2] = 0.0
        u = ray / max(np.linalg.norm(ray), 1e-6)
        return abs(float(y[0] * -u[1] + y[1] * u[0]))

    def _lat_ok_inactive(self, tr, z):
        """TrackerConfig.maha_lat_inactive."""
        if tr.hits < self.cfg.min_hits or tr.active:
            return True
        return self._lat_innov(tr, z) <= self.cfg.maha_lat_inactive

    def _reacq_ok(self, tr, z, mode):
        """TrackerConfig.reacq_*: may a confirmed track that has been without a measurement for >= reacq_gap frames be
        re-acquired by the measurement z in this association stage?"""
        c = self.cfg
        if tr.hits < c.min_hits or tr.tsu < c.reacq_gap:
            return True
        y = np.asarray(z, float) - tr.x[:3]
        cam = self.cam_w if self.cam_w is not None else np.zeros(3)
        ray = tr.x[:3] - cam
        ray[2] = 0.0
        u = ray / max(np.linalg.norm(ray), 1e-6)
        lat = abs(float(y[0] * -u[1] + y[1] * u[0]))
        dist = float(np.hypot(y[0], y[1]))
        within = (lat <= c.reacq_lat and dist <= c.reacq_dist) if mode == 'maha' else dist <= c.reacq_iou_dist
        if within or not c.reacq_direction or not tr.active or len(tr.hist) < 3:
            return within
        # Use actual observations, not the extrapolated track. The original
        # class, IoU and Mahalanobis constraints still apply to every pair.
        last = tr.hist[-1][1][:2]
        direction = last - tr.hist[-3][1][:2]
        return bool(direction @ (np.asarray(z)[:2] - last) > 0.)

    @staticmethod
    def _update(tr, z, R, obs=H):
        S = obs @ tr.P @ obs.T + R
        K = np.linalg.solve(S, obs @ tr.P).T
        tr.x = tr.x + K @ (z - obs @ tr.x)
        I_KH = np.eye(5) - K @ obs
        tr.P = I_KH @ tr.P @ I_KH.T + K @ R @ K.T   # Joseph form
