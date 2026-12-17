"""Strictly online pipeline: frame t -> cached per-frame detection/depth -> 3D lift -> tracker -> output.

`run_sequence` is a generator over frames; the tracker object is created fresh per sequence and the
output for frame t is yielded (final) before frame t+1 is read.
"""
import time
from pathlib import Path
from dataclasses import dataclass, field, replace

import numpy as np

from .dataset import iter_frames
from .egopose import PoseExtrapolator
from .gap_motion import GapFusion
from .lift import CueBias, LiftParams, NetSelfCal, _fuse_vals, _fusion, lift_frame
from .road_plane import RoadPlane
from .road_parallax import RoadParallax
from .box_bottom import BoxBottom
from .road_grid import GridFrame
from .rider_memory import RiderMemory, load_poses
from .contact import ContactEstimator
from .metric_surface import MODES as SURFACE_MODES, MetricSurface
from .tracker import OnlineTracker, TrackerConfig
from .vision import VisionCache, descriptors, instance_sampler, supplement, vision_kind


@dataclass
class MeasNoise:
    lat: tuple = (0.20, 0.010)    # lateral std (m) = a + b * range
    up: tuple = (0.15, 0.005)     # vertical std (m)
    ray_floor: float = 0.03       # minimum relative std along the ray
    report_lat: float = 1.0       # lateral std multiplier for reliable, unclipped reporting boxes


@dataclass
class Timing:
    meas: str = 'released'        # pose / time of the image: 'released' (pose as given, frame ts) | 'cam' (extrapolated to camera ts)
                                  # | 'camobj' (camera ts for the object state, released pose)
                                  # | 'camfr' (camera ts; released pose = ego at frame ts, moved to the camera ts)
    out: str = 'released'         # 'released' | 'frame' | 'cam' | 'lagstatic' | 'exposure' (per-measurement lag)
    assume_static_start: bool = False  # 10g used capture time before the first velocity estimate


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
    gap_motion: bool = False
    gap_ramp: bool = False
    fusion: int = 0
    instance_depth: float = 0.
    scooter_depth_tag: str = ''   # optional separate cache + calibration for scooters
    ground_plane: int = 0         # Track01: >0 -> road-plane normal from road markings (mot.road_plane) after this many
                                  # distinct static images of the sequence; earlier frames keep the assumed plane
    ground_plane_tophat: int = 41     # white-paint top-hat window (px)
    ground_plane_bottom: float = 0.95 # lowest image row used, as a fraction of the height (above the ego hood)
    ground_plane_fallback: tuple = None  # (tophat, bottom) second pass, only if the first is not accepted
    contact: str = ''
    metric_grid: str = ''
    rider_memory: str = ''
    heading_cues: str = ''
    road_px: str = ''             # Track02 multi-frame road geometry for the ground cue (mot.road_parallax):
                                  # '' off | 'measure' (diagnostics only, output unchanged) | 'apply' (write-time shift)
                                  # | 'synthetic' (fixed +0.5 m fused depth, path check only)
    road_px_range: tuple = (20.0, 35.0)  # ego range (m) of the baseline measurement where a correction is applied
    box_check: bool = False       # diagnostics: independent checks of each box bottom (mot.box_bottom), output unchanged
    out_dyn: str = ''             # written position only (tracker out_alt): ground + height share one box bottom; with
                                  # the flow-checked bottom discrepancy as its std, their combined weight is lowered
                                  # for that common error. '' off | 'apply' | 'zero' (path check, no correction)
    out_cues: tuple = ()          # cue set for the written position only (independent output filter, tracker out_alt);
                                  # () off. The fusion is redone without the other cues; association is unchanged


# Reproducible Track01 runs sharing detector, data association and activity tests.
TRACK01_RECIPE = (
    'rider_mode=require+rider_min_ratio=0.5+unmatched_iou=0.5+act_max_range=55+ego_radial_kappa=0.1'
    '+img=hold,fast+seg=m2f_cs+xwait=1+out_t={clock}+geom_static=cappos+same_class=1+depth=moge2'
    '+act_max_range_car=45+lift.cue_bias_n=30+lift.cue_bias_cls=Scooter+det=yolo11x_1440_tta'
    '+img_border_n=3+lift.cut_car_wh=99+robust_d2=11.34+headoff+lift.bus_truck_iou=0.7'
    '+maha_lat_inactive=1.5+rider_window=10'
)
_T1_H = TRACK01_RECIPE.format(clock='exposure') + '+lift.report_scatter=1'
_T1_I = _T1_H + '+coast_static=5+coast_rms=2'
_T1_K = _T1_I + '+report_lat=0.5'
_T1_M = _T1_I + '+report_motion_n=5'
_T1_N = _T1_I + '+gate_before_assignment=1'
_T1_U = _T1_M + '+gate_before_assignment=1+reacq_gap=5+reacq_iou_dist=8+reacq_direction=1'
_T1_RANGE = _T1_M + '+gate_before_assignment=1+reacq_iou_dist=8+reacq_range_ratio=0.5'
_T1_CAR_ID = '+reid=0.7+reid_car_veto=1'
_T1_MASK = '+instance_depth=0.5'
_T1_STEP = '+report_step_limit=3'
_T1_METRIC = _T1_MASK + '+scooter_depth=ma_depth'
TRACK01_VARIANTS = {
    't1_10f': TRACK01_RECIPE.format(clock='lagstatic'),
    't1_10g': TRACK01_RECIPE.format(clock='exposure') + '+assume_static_start',
    't1_10h': _T1_H,
    # Five releases per target definition; 2 m is the midpoint of the HOTA distance gates.
    't1_10i': _T1_I,
    # Separate lateral calibration from the coverage change in 10i.
    't1_10j': _T1_H + '+report_lat=0.5',
    't1_10k': _T1_K,
    't1_10l': _T1_K + '+exit_width_n=3',
    't1_10m': _T1_M,
    't1_10n': _T1_N,
    't1_10o': _T1_N + '+reacq_gap=5+reacq_iou_dist=8',
    't1_10p': _T1_K + '+report_motion_n=5',
    't1_10q': _T1_M + '+report_step_limit=1',
    't1_10r': _T1_M + '+report_step_limit=2',
    't1_10s': _T1_M + '+report_step_limit=3',
    't1_10t': _T1_M + '+lift.semantic_depth=1',
    't1_10u': _T1_U,
    't1_10v': _T1_M + '+gap_motion',
    't1_10w': _T1_M + '+gap_motion_ramp',
    't1_10x': _T1_M + '+reid=0.7',
    't1_10y': _T1_M + '+fusion=1',
    't1_10z': _T1_M + _T1_MASK,
    't1_11a': _T1_RANGE,
    't1_11b': _T1_M + _T1_CAR_ID,
    't1_11c': _T1_RANGE + '+fusion=1',
    't1_11d': _T1_RANGE + _T1_CAR_ID,
    't1_11e': _T1_RANGE + '+reacq_gap=5+reacq_direction=1',
    't1_11f': _T1_RANGE + '+instance_depth=0.5',
    't1_11g': _T1_RANGE + '+reacq_gap=5+reacq_direction=1+instance_depth=0.5',
    't1_11h': _T1_M + '+fusion=3+instance_depth=0.5',
    't1_11i': _T1_U + _T1_MASK,
    't1_11j': _T1_M + _T1_MASK + _T1_STEP,
    't1_11k': _T1_M + _T1_MASK + '+scooter_depth=ma_point' + _T1_STEP,
    't1_11l': _T1_M + _T1_METRIC + _T1_STEP,
    't1_11m': _T1_U + _T1_METRIC + _T1_STEP,
    't1_11n': _T1_U + _T1_MASK + '+scooter_depth=ma_point' + _T1_STEP,
    't1_11o': _T1_M + _T1_METRIC,
    't1_11p': _T1_U + _T1_METRIC,
    't1_12a': _T1_M + '+lift.ground_gate_net=0.3',
    't1_12b': _T1_U + '+lift.ground_gate_net=0.3',
    't1_12c': _T1_M + '+img_fast_n=3',
    't1_12d': _T1_M + '+xwait_min_meas=5',
    't1_13a': _T1_M + '+ground_plane=30',
    # 13a + keep the thick S01 stop line (45 px tall): a second road direction for S01
    't1_13b': _T1_M + '+ground_plane=30+gp_tophat=121+gp_bottom=0.985',   # S02 rejected at frame 35: do not use
    't1_13c': _T1_M + '+ground_plane=30+gp_fallback=121,0.985',           # 13a, thick-line pass only if rejected
    # 13c + riders on a lane-aligned scooter are released without motion evidence (T2-6 on Track02)
    't1_14a': _T1_M + '+ground_plane=30+gp_fallback=121,0.985+rider_release=0.8',
    # 14a + horizon band (y 380-580) detected again at 2x, boxes added only where the full pass has none
    't1_15a': _T1_M + '+ground_plane=30+gp_fallback=121,0.985+rider_release=0.8+det=yolo11x_1440_tta_band2x',
    # 14a + reporting-only motion model: sideways acceleration limited (m/s^2) for moving tracks
    't1_16a': _T1_M + '+ground_plane=30+gp_fallback=121,0.985+rider_release=0.8+report_qlat=1.0',
    't1_16b': _T1_M + '+ground_plane=30+gp_fallback=121,0.985+rider_release=0.8+report_qlat=0.5',
    't1_16c': _T1_M + '+ground_plane=30+gp_fallback=121,0.985+rider_release=0.8+report_qlat=2.0',
    # 14a + new output ID after a heading reversal (> 120 deg within 10 frames at >= 2 m/s)
    't1_17a': _T1_M + '+ground_plane=30+gp_fallback=121,0.985+rider_release=0.8+split_reversal_k=10',
    # 17a, but only for tracks with >= 30 measurements (early splits after birth were spurious)
    't1_17b': _T1_M + '+ground_plane=30+gp_fallback=121,0.985+rider_release=0.8+split_reversal_k=10'
              '+split_reversal_min_hits=30',
}
for _suffix, _mode in zip('abcd', ('ground', 'shared', 'flow', 'local')):
    TRACK01_VARIANTS['t1_18' + _suffix] = TRACK01_VARIANTS['t1_14a'] + '+contact=' + _mode
TRACK01_VARIANTS['t1_18e'] = TRACK01_VARIANTS['t1_14a'] + '+contact_assoc=0.05'
TRACK01_VARIANTS['t1_18f'] = TRACK01_VARIANTS['t1_18a'] + '+contact_assoc=0.05'
_CAR_MODES = dict(a='perspective', b='face', c='entry', d='all', e='enter_only',
                  f='exit_cov', g='borders', h='exit_depth', i='border_depth')
for _suffix, _mode in _CAR_MODES.items():
    TRACK01_VARIANTS['t1_19' + _suffix] = TRACK01_VARIANTS['t1_18e'] + '+car_geometry=' + _mode
_OCCLUSION_MODES = dict(a='uncertainty', b='edge', c='wheel', d='bearing', e='guard',
                        f='grid', g='grid_no_wheel')
for _suffix, _mode in _OCCLUSION_MODES.items():
    TRACK01_VARIANTS['t1_20' + _suffix] = TRACK01_VARIANTS['t1_19i'] + '+car_occlusion=' + _mode
_BODY_MODES = dict(a='partial', b='bearing', c='pose', d='continuous')
for _suffix, _mode in _BODY_MODES.items():
    TRACK01_VARIANTS['t1_21' + _suffix] = TRACK01_VARIANTS['t1_20f'] + '+body_fit=' + _mode
# 21d + keep the last reliable heading below the speed gate; its std grows with distance / 5 m minimum turning radius
TRACK01_VARIANTS['t1_22a'] = TRACK01_VARIANTS['t1_21d'] + '+heading_hold=5.0'
# 22a for cars only: 5 m is a car's minimum turning radius, a scooter's is much smaller
TRACK01_VARIANTS['t1_22b'] = TRACK01_VARIANTS['t1_22a'] + '+heading_hold_cls=Car'
# 22b without the speed gate: offset averaged over the velocity-direction uncertainty (birth and slow tracks)
TRACK01_VARIANTS['t1_23a'] = TRACK01_VARIANTS['t1_22b'] + '+heading_soft=1'
TRACK01_VARIANTS['t1_23b'] = TRACK01_VARIANTS['t1_23a'] + '+heading_soft_cls=Car'
# 22b + occlusion-aware network depth for cars (Dev M02: the far-car net error -16..-18 % comes from two partly
# occluded cars in the next lane; the box-height cue of the same cars is within 2 %)
TRACK01_VARIANTS['t1_24a'] = TRACK01_VARIANTS['t1_22b'] + '+lift.occ_mask=1'
# 22b + the occlusion-masked depth for the reporting filter only (association / activity keep the unmasked depth)
TRACK01_VARIANTS['t1_25a'] = TRACK01_VARIANTS['t1_22b'] + '+lift.occ_report=1'
# Isolate the per-track size model from optical range and low-speed heading hold.
TRACK01_VARIANTS['t1_30a'] = TRACK01_VARIANTS['t1_21d'] + '+vehicle_shape=bearing'
TRACK01_VARIANTS['t1_30b'] = TRACK01_VARIANTS['t1_21d'] + '+vehicle_shape=range'
TRACK01_VARIANTS['t1_30c'] = TRACK01_VARIANTS['t1_22b'] + '+vehicle_shape=range'
TRACK01_VARIANTS['t1_30d'] = TRACK01_VARIANTS['t1_21d'] + '+vehicle_shape=guarded'
TRACK01_VARIANTS['t1_30e'] = TRACK01_VARIANTS['t1_22b'] + '+vehicle_shape=guarded'
for _suffix, _surface in zip('abcde', SURFACE_MODES):
    TRACK01_VARIANTS['t1_31' + _suffix] = TRACK01_VARIANTS['t1_30e'] + '+metric_grid=' + _surface
TRACK01_VARIANTS['t1_31f'] = TRACK01_VARIANTS['t1_30e'] + '+heading_cues=ground'
TRACK01_VARIANTS['t1_31g'] = TRACK01_VARIANTS['t1_30e'] + '+heading_cues=surface'
TRACK01_VARIANTS['t1_32a'] = TRACK01_VARIANTS['t1_30e'] + '+scooter_bridge=first'
TRACK01_VARIANTS['t1_32b'] = TRACK01_VARIANTS['t1_30e'] + '+scooter_bridge=chain'
TRACK01_VARIANTS['t1_32c'] = TRACK01_VARIANTS['t1_30e'] + '+scooter_bridge=seed'
TRACK01_VARIANTS['t1_33a'] = TRACK01_VARIANTS['t1_30e'] + '+rider_memory=occlusion'
TRACK01_VARIANTS['t1_33b'] = TRACK01_VARIANTS['t1_33a'] + '+scooter_bridge=seed'
TRACK01_VARIANTS['t1_33c'] = TRACK01_VARIANTS['t1_30e'] + '+rider_memory=small+scooter_bridge=seed'
TRACK01_VARIANTS['t1_34a'] = TRACK01_VARIANTS['t1_30e'] + '+truck=0.8'
TRACK01_VARIANTS['t1_34b'] = TRACK01_VARIANTS['t1_30e'] + '+lift.commercial=1'
TRACK01_VARIANTS['t1_34c'] = TRACK01_VARIANTS['t1_34b'] + '+queue_memory=1'
TRACK01_VARIANTS['t1_34d'] = TRACK01_VARIANTS['t1_34c'] + '+lift.cue_bias_n=0'


def variant(name):
    name = TRACK01_VARIANTS.get(name, name)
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
        elif part.startswith('scooter_depth='):
            cfg.scooter_depth_tag = part.split('=', 1)[1]
            if cfg.scooter_depth_tag not in ('ma_point', 'ma_depth'):
                raise ValueError('Unknown scooter depth model')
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
        elif part.startswith('ground_plane='):
            cfg.ground_plane = int(part[13:])
        elif part.startswith('heading_cues='):
            cfg.heading_cues = part.split('=', 1)[1]
            if cfg.heading_cues not in ('ground', 'surface'):
                raise ValueError('Unknown heading cue set')
        elif part.startswith('rider_memory='):
            cfg.rider_memory = part.split('=', 1)[1]
            if cfg.rider_memory not in ('occlusion', 'small'):
                raise ValueError('Unknown rider memory mode')
        elif part.startswith('road_px='):
            cfg.road_px = part.split('=', 1)[1]
            if cfg.road_px not in ('measure', 'apply', 'synthetic'):
                raise ValueError('Unknown road_px mode')
        elif part == 'box_check=1':
            cfg.box_check = True
        elif part.startswith('out_dyn='):
            cfg.out_dyn = part.split('=', 1)[1]
            if cfg.out_dyn not in ('apply', 'zero'):
                raise ValueError('Unknown out_dyn mode')
            cfg.box_check = True
        elif part.startswith('out_cues='):
            cfg.out_cues = tuple(part.split('=', 1)[1].split(','))
        elif part.startswith('road_px_range='):
            lo, hi = part.split('=', 1)[1].split(',')
            cfg.road_px_range = (float(lo), float(hi))
        elif part.startswith('metric_grid='):
            cfg.metric_grid = part.split('=', 1)[1]
            if cfg.metric_grid not in SURFACE_MODES:
                raise ValueError('Unknown metric grid mode')
        elif part.startswith('contact='):
            cfg.contact = part[8:]
            if cfg.contact not in ('ground', 'shared', 'flow', 'local'):
                raise ValueError('Unknown ground contact mode')
        elif part.startswith('gp_tophat='):
            cfg.ground_plane_tophat = int(part[10:])
        elif part.startswith('gp_bottom='):
            cfg.ground_plane_bottom = float(part[10:])
        elif part.startswith('gp_fallback='):   # e.g. gp_fallback=121,0.985
            th, bf = part[12:].split(',')
            cfg.ground_plane_fallback = (int(th), float(bf))
        elif part == 'assume_static_start':
            cfg.timing.assume_static_start = True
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
        elif part.startswith('fusion='):
            cfg.fusion = int(part.split('=')[1])
        elif part.startswith('instance_depth='):
            cfg.instance_depth = float(part.split('=')[1])
        elif part in ('gap_motion', 'gap_motion_ramp'):
            cfg.gap_motion = True
            cfg.gap_ramp = part == 'gap_motion_ramp'
        elif part.startswith('report_lat='):
            cfg.noise.report_lat = float(part.split('=')[1])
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
    if cfg.fusion not in (0, 1, 2, 3) or not 0 <= cfg.instance_depth <= 1 or not 0 <= cfg.tracker.reid <= 1:
        raise ValueError('Invalid vision setting')
    if cfg.tracker.reid and (cfg.det_tag != 'yolo11x_1440_tta' or cfg.fusion or cfg.instance_depth):
        raise ValueError('Re-ID requires the same YOLO TTA merged boxes used by the descriptor cache')
    if cfg.instance_depth and 'net' not in cfg.lift.use:
        raise ValueError('Instance depth requires a network depth cue')
    if cfg.scooter_depth_tag and (net_tag != 'moge2' or 'net' not in cfg.lift.use or cfg.gap_motion
                                 or cfg.flow_tag or cfg.lift.pro_classes):
        raise ValueError('Separate scooter depth requires MoGe-2 as the primary net and no flow, gap or Depth Pro cue')
    if (cfg.gap_motion or cfg.lift.semantic_depth) and (cfg.seg_tag != 'm2f_cs' or not cfg.depth_tag):
        raise ValueError('semantic sampling and gap motion require seg=m2f_cs and depth')
    if cfg.gap_motion and (cfg.timing.out != 'exposure' or cfg.tracker.coast_static <= 0 or cfg.tracker.coast_rms <= 0):
        raise ValueError('gap_motion requires exposure timing and bounded static coasting')
    if cfg.tracker.reacq_direction and cfg.tracker.reacq_gap <= 0:
        raise ValueError('reacq_direction requires a positive reacq_gap')
    if cfg.tracker.reid_car_veto not in (0, 1) or (cfg.tracker.reid_car_veto and not cfg.tracker.reid):
        raise ValueError('reid_car_veto requires a positive reid threshold')
    if cfg.tracker.reacq_range_ratio and not (0 < cfg.tracker.reacq_range_ratio < float('inf')
            and cfg.tracker.gate_before_assignment and 0 < cfg.tracker.reacq_iou_dist < float('inf')):
        raise ValueError('Range checks need a positive ratio, an absolute distance floor and pre-assignment gating')
    if cfg.road_px and (cfg.seg_tag != 'm2f_cs' or cfg.lift.cue_bias_n > 0 or cfg.contact or cfg.lift_static is not None
                        or cfg.timing.meas != 'released' or cfg.timing.out != 'released'):
        raise ValueError('road_px needs seg=m2f_cs, released timing and no cue bias, contact or static lift')
    if cfg.out_dyn and (cfg.out_cues or cfg.lift.huber_c > 0 or cfg.lift.consensus_k > 0):
        raise ValueError('out_dyn needs the plain inverse-variance fusion and no out_cues')
    if cfg.out_cues and (cfg.road_px or cfg.tracker.heading_offset or cfg.lift.cue_bias_n > 0 or cfg.contact
                         or cfg.timing.out != 'released' or not set(cfg.out_cues) <= set(cfg.lift.use)):
        raise ValueError('out_cues needs released timing, a subset of lift.use and no road_px, headoff, cue bias, contact')
    if cfg.timing.out == 'exposure' and cfg.timing.meas != 'released':
        raise ValueError('out_t=exposure requires frame-time tracking (meas_t=released)')
    if cfg.timing.assume_static_start and cfg.timing.out != 'exposure':
        raise ValueError('assume_static_start requires out_t=exposure')
    if cfg.tracker.car_occlusion and (cfg.tracker.car_occlusion not in _OCCLUSION_MODES.values()
                                       or cfg.seg_tag != 'm2f_cs'
                                       or (not cfg.tracker.moving_grid
                                           and (not cfg.tracker.car_geometry or cfg.ground_plane < 1))):
        raise ValueError('car_occlusion needs static car geometry, road plane and m2f_cs')
    if cfg.tracker.moving_grid and (not cfg.tracker.car_occlusion or cfg.timing.out != 'exposure'
                                    or not (cfg.lift.report_scatter or cfg.noise.report_lat != 1.)):
        raise ValueError('moving_grid needs car_occlusion and a moving-ego reporting filter (out_t=exposure)')
    if cfg.lift.commercial and (cfg.seg_tag != 'm2f_cs' or net_tag != 'moge2' or cfg.lift.truck_as_car
                                or cfg.flow_tag or cfg.lift.commercial != 1):
        raise ValueError('Commercial boxes need MoGe-2, m2f_cs and a single class policy')
    if cfg.rider_memory and (cfg.ground_plane < 1 or cfg.seg_tag != 'm2f_cs' or cfg.tracker.assoc != 'iou'):
        raise ValueError('Rider memory needs a road plane, m2f_cs and image association')
    if cfg.tracker.scooter_bridge and (cfg.tracker.scooter_bridge not in ('first', 'chain', 'seed')
                                       or cfg.tracker.assoc != 'iou' or cfg.tracker.min_hits < 3):
        raise ValueError('Scooter bridge needs IoU tracking and at least three hits')
    if cfg.heading_cues and (not cfg.tracker.heading_offset or cfg.timing.out != 'exposure'
                             or cfg.metric_grid or cfg.lift.occ_report):
        raise ValueError('Heading cue weights need headoff and the original fused reporting centre')
    if cfg.metric_grid and (cfg.ground_plane < 1 or cfg.seg_tag != 'm2f_cs' or net_tag != 'moge2'
                            or cfg.contact or cfg.lift.occ_report or cfg.lift.net_selfcal
                            or 'ground' not in cfg.lift.use or cfg.timing.out != 'exposure'):
        raise ValueError('Metric grid needs a road plane, m2f_cs, moge2 and an independent reporting filter')
    if cfg.lift.occ_report and (cfg.lift.occ_mask or 'net' not in cfg.lift.use or cfg.timing.out != 'exposure'
                                or not cfg.lift.report_scatter):
        raise ValueError('occ_report needs the net cue, an unmasked association depth and the reporting filter')
    if cfg.tracker.heading_soft and (cfg.tracker.heading_soft != 1 or not cfg.tracker.heading_offset):
        raise ValueError('heading_soft needs headoff')
    if cfg.tracker.heading_hold and (cfg.tracker.heading_hold < 0 or not cfg.tracker.heading_offset):
        raise ValueError('heading_hold needs headoff and a positive minimum turning radius')
    if cfg.tracker.body_fit and (cfg.tracker.body_fit not in _BODY_MODES.values()
                                 or cfg.tracker.car_occlusion != 'grid'):
        raise ValueError('body_fit needs a supported mode and the static wheel grid')
    if cfg.tracker.vehicle_shape and (cfg.tracker.vehicle_shape not in ('bearing', 'range', 'guarded')
                                      or cfg.tracker.body_fit != 'continuous'):
        raise ValueError('vehicle_shape requires a valid mode and continuous body matching')
    if cfg.tracker.car_geometry and (cfg.tracker.car_geometry not in _CAR_MODES.values()
                                     or cfg.timing.out != 'exposure' or not cfg.tracker.heading_offset
                                     or cfg.tracker.exit_width_n or static_geom is None
                                     or cfg.tracker.img_mode in ('', 'off')):
        raise ValueError('car_geometry needs static geometry, image history, exposure, headoff and no exit extrapolation')
    if cfg.tracker.report_motion_n and (cfg.tracker.report_motion_n < 3 or cfg.timing.out != 'exposure'):
        raise ValueError('report_motion_n requires a window of at least 3 and out_t=exposure')
    if cfg.tracker.report_step_limit and (cfg.tracker.report_step_limit not in (1, 2, 3) or cfg.timing.out != 'exposure'
                                          or not 0. < cfg.tracker.sig_v0 < float('inf')):
        raise ValueError('report_step_limit requires mode 1, 2 or 3, out_t=exposure and a finite positive sig_v0')
    if cfg.lift.report_scatter and cfg.timing.out != 'exposure':
        raise ValueError('lift.report_scatter requires out_t=exposure')
    if cfg.tracker.exit_width_n and (cfg.tracker.exit_width_n < 2 or cfg.timing.out != 'exposure'
                                     or cfg.tracker.img_mode in ('', 'off')):
        raise ValueError('exit_width_n requires at least two complete boxes, image history and out_t=exposure')
    if not 0. < cfg.noise.report_lat <= 1. or (cfg.noise.report_lat != 1. and cfg.timing.out != 'exposure'):
        raise ValueError('report_lat must be in (0,1] and requires out_t=exposure')
    if cfg.contact and (cfg.seg_tag != 'm2f_cs' or cfg.ground_plane < 1 or cfg.lift.net_selfcal):
        raise ValueError('Contact inference requires m2f_cs, a road plane and fixed net calibration')
    if net_tag is not None:
        from .lift import net_geom
        cfg.depth_tag = net_tag
        cfg.flow_geom = cfg.lift.geom   # the flow cache's z_raw is raw DAv2 depth: keep converting with its constants
        cfg.lift.geom = net_geom(cfg.lift.geom, net_tag, 'cap' if geom_set in ('cap', 'cappos') else 'frame',
                                 cfg.scooter_depth_tag)
    if static_geom is not None:
        from dataclasses import replace
        from .lift import GEOM_SETS, net_geom
        geom = GEOM_SETS[static_geom]()
        if net_tag is not None:     # the static-ego sets are capture-time position constants -> capture-time net fit
            geom = net_geom(geom, net_tag, 'cap' if static_geom in ('cap', 'cappos') else 'frame',
                            cfg.scooter_depth_tag)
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


def report_lat_scale(m, cfg, calib):
    """A cropped box or a scooter without its rider is not a reliable bearing."""
    if cfg.noise.report_lat == 1. or m.score < cfg.tracker.high_score or (m.cls == 'Scooter' and not m.rider):
        return 1.
    a, b, c, d = m.box
    if min(a, b, calib.width - c, calib.height - d) <= cfg.lift.border:
        return 1.
    return cfg.noise.report_lat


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


from .kerb import KerbLines  # noqa: E402


def kerb_sides(lab, box, width):
    """(left, right) share of Cityscapes 'sidewalk' (train id 1) in the ground-contact band beside the box:
    rows y2 - 0.08 h .. y2 + 0.04 h, half a box width outside each side (this frame's map only)."""
    if lab is None:
        return None
    H, W = lab.shape
    sc = W / float(width)
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1

    def share(xa, xb):
        ys = slice(min(max(int((y2 - 0.08 * h) * sc), 0), H), min(max(int((y2 + 0.04 * h) * sc) + 1, 0), H))
        xs = slice(min(max(int(xa * sc), 0), W), min(max(int(xb * sc) + 1, 0), W))
        v = lab[ys, xs]
        return float((v == 1).mean()) if v.size else 0.0
    return share(x1 - 0.5 * w, x1 - 0.05 * w), share(x2 + 0.05 * w, x2 + 0.5 * w)


def load_seg(cfg, seq):
    root = Path(__file__).resolve().parents[1]
    z = np.load(root / 'outputs/cache/seg' / cfg.seg_tag / ('%s.npz' % seq))
    return dict(zip(z['ids'], z['labels']))


def load_scooter_depth(cfg, seq):
    """Return single-image predictions indexed by frame. No cross-frame scaling or smoothing."""
    if not cfg.scooter_depth_tag:
        return None
    root = Path(__file__).resolve().parents[1]
    path = root / 'outputs/cache/depth' / cfg.scooter_depth_tag / (seq + '.npz')
    with np.load(path, allow_pickle=False) as data:
        ids, maps = data['ids'], data['depth']
        if maps.ndim != 3 or len(set(ids)) != len(ids) or len(ids) != len(maps):
            raise ValueError(f'Invalid scooter depth cache: {path}')
        return dict(zip(ids, maps))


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


def dyn_offset(m, row, lp, cam_c, mode):
    """Ego offset of the same detection fused with a shared box-bottom error on ground and height (None = same).

    Two cues with a common additive error e_c (std s_c) have a weighted mean of variance 1/W + s_c^2, W their summed
    inverse variances. The pair keeps its internal ratio and gets the weight 1/(1/W + s_c^2); net is unchanged. s_c is
    the log-depth change of the two cues for a bottom error equal to the flow-checked discrepancy |y2 - flow_y|.
    Not applied without the flow check, with a cut or occluded box, or when the net window is not mostly the target
    or a nearer box covers it."""
    row['dyn'] = 0
    if mode == 'zero' or not np.isfinite(row.get('flow_y', np.nan)) or row['cut'] or row['occluded'] \
            or row.get('net_target', 0.) < .5 or row.get('net_fg', 1):
        return None
    vals = [(k, v) for k, v in m.cues.items() if k in ('ground', 'height', 'net') and np.isfinite(v) and v > .5]
    keys = [k for k, _ in vals]
    if not {'ground', 'height', 'net'} <= set(keys):
        return None
    d = abs(row['y2'] - row['flow_y'])
    sc = d * .5 * (abs(row['s_ground']) / m.cues['ground'] + abs(row['s_height']) / m.cues['height'])
    if not np.isfinite(sc) or sc <= 0:
        return None
    z0, w, lz = _fuse_vals(vals, m.cls, lp)
    geo = np.array([k in ('ground', 'height') for k in keys])
    W = w[geo].sum()
    w = w.copy()
    w[geo] *= (1. / (1. / W + sc * sc)) / W
    z = float(np.exp((w * lz).sum() / w.sum()))
    row.update(dyn=1, dyn_sc=float(sc), dyn_scale=float(w[geo].sum() / W), dyn_dz=z - m.zc)
    return (np.asarray(m.xyz) - cam_c) * (z / m.zc - 1.)


def alt_offset(m, cues, lp, cam_c):
    """Ego offset of the same detection fused from `cues` only (same fuser, weights renormalised); None = same."""
    alt = {k: v for k, v in m.cues.items() if k in cues}
    z = _fusion(alt, m.cls, lp)[0] if alt else np.nan
    if not np.isfinite(z):
        return None
    return (np.asarray(m.xyz) - cam_c) * (z / m.zc - 1.)


def layer_rows(fr, meas, log, t_meas):
    """Diagnostics: one row per track per frame, joining the KF layers with the cues of the detection it took."""
    tracks = {}
    for e in log:
        row = tracks.setdefault(e['uid'], dict(Id=fr.id, ts=fr.timestamp_ns, cam_ts=fr.camera_timestamp_ns,
                                               meas_ts=int(t_meas), duplicate=int(fr.duplicate), uid=e['uid']))
        for k, v in e.items():
            if k == 'kind':
                if v not in ('gate', 'cand'):
                    row['updated' if v != 'output' else 'output'] = 1
                row['birth'] = int(v == 'birth') or row.get('birth', 0)
            elif isinstance(v, np.ndarray) and v.shape == (3, 3):
                for i in range(3):
                    for j in range(i, 3):
                        row[f'{k}_{i}{j}'] = float(v[i, j])
            elif isinstance(v, np.ndarray):
                for axis, x in zip('xyz', v):
                    row[f'{k}_{axis}'] = float(x)
            elif k != 'uid':
                row[k] = v
    for row in tracks.values():
        if 'det' in row:
            m = meas[row['det']]
            row.update(det_cls=m.cls, score=m.score, zc=m.zc, fused_x=float(m.xyz[0]), fused_y=float(m.xyz[1]),
                       fused_z=float(m.xyz[2]), x1=m.box[0], y1=m.box[1], x2=m.box[2], y2=m.box[3], rider=int(m.rider))
            for cue in ('ground', 'height', 'net'):
                row['z_' + cue] = m.cues.get(cue, np.nan)
                row['w_' + cue] = (m.shares or {}).get(cue, 0.)
    return list(tracks.values())


def road_corrections(roadpx, fr, raw, lab, meas, lp, cfg, cam_c):
    """Per-detection ground-cue correction from the causal road geometry (mot.road_parallax).

    Returns diagnostics rows and, per detection, an ego offset along its camera ray (None = no correction). The
    offset is the fused-depth change obtained by adding the ground-cue correction to the unchanged cue set."""
    roadpx.begin(fr, lab, [tuple(r[:4]) for r in raw if r[4] >= .1])
    boxes = [m.box for m in meas]
    rows, shifts = [], []
    lo, hi = cfg.road_px_range
    for k, m in enumerate(meas):
        rng = float(np.hypot(m.xyz[0], m.xyz[1]))
        g = m.cues.get('ground', np.nan)
        if np.isfinite(g) and g > .5:
            dz, diag = roadpx.delta(m.box, boxes, lp.border)
        else:
            dz, diag = 0., dict(roadpx.frame_diag, reason='no_ground')
        z_check = _fusion(m.cues, m.cls, lp)[0]
        if abs(z_check - m.zc) > 1e-9 * max(1., m.zc):
            raise ValueError('Fused depth is not reproducible from the stored cues')
        dzf = 0.
        if cfg.road_px == 'synthetic':
            dzf = .5 if np.isfinite(g) and g > .5 and not fr.duplicate else 0.
        elif dz != 0.:
            dzf = float(_fusion(dict(m.cues, ground=g + dz), m.cls, lp)[0] - m.zc)
        in_range = lo <= rng <= hi
        shift = (np.asarray(m.xyz) - cam_c) * (dzf / m.zc) if in_range and dzf != 0. else None
        shifts.append(shift)
        rows.append(dict(Id=fr.id, det=k, cls=m.cls, score=m.score, x=float(m.xyz[0]), y=float(m.xyz[1]),
                         range=rng, zc=m.zc, ground=g, ground_share=m.ground_weight, dz_ground=dz, dz_fused=dzf,
                         in_range=int(in_range), applied=int(shift is not None), **diag))
    return rows, shifts


def run_sequence(dataset, role, seq, cfg, dets=None, depth=None, depth_pro=None, seg=None, scooter_depth=None,
                 *, source=None):
    """Yield (frame, measurements, outputs, timing_ms) for one sequence, strictly in time order.
    seg: frame id -> semantic label map (only that frame's map is used at each step)."""
    tracker = None
    kind = vision_kind(cfg)
    if source is not None and (kind or cfg.rider_memory or cfg.scooter_depth_tag or cfg.lift.pro_classes):
        raise ValueError('Unsupported side input in live mode')
    vision = VisionCache(kind, seq) if kind else None
    poses = load_poses(seq) if cfg.rider_memory else None
    if source is None and seg is None and cfg.seg_tag:
        seg = load_seg(cfg, seq)
    if scooter_depth is None:
        scooter_depth = load_scooter_depth(cfg, seq)
    elif not cfg.scooter_depth_tag:
        raise ValueError('A separate scooter map needs its own calibration')
    flow = load_flow(cfg, seq) if cfg.flow_tag and source is None else None
    for fr in iter_frames(dataset, role, only_seq=[seq] if seq else None):
        if source is not None:
            raw_frame, depth_frame, labels, features = source.read(fr)
            dets, depth = {fr.id: raw_frame}, {fr.id: depth_frame}
            seg, flow = {fr.id: labels}, {fr.id: features}
        t0 = time.perf_counter()
        if fr.is_start:
            gap = GapFusion(ramp=cfg.gap_ramp) if cfg.gap_motion else None
            tracker = OnlineTracker(cfg.tracker)     # fresh state per sequence
            memory = RiderMemory(cfg.rider_memory == 'small') if cfg.rider_memory else None
            contact = ContactEstimator(cfg.contact) if cfg.contact else None
            fixed_surface = None
            ext = PoseExtrapolator()
            extf, last_T = PoseExtrapolator(), None   # 'camfr': released poses taken as valid at the frame time
            last_lag_ns = 0                             # 'lagstatic': capture lag of the latest distinct image
            selfcal = NetSelfCal(cfg.lift) if cfg.lift.net_selfcal else None
            cuebias = CueBias(cfg.lift) if cfg.lift.cue_bias_n > 0 else None   # per-sequence state
            plane = RoadPlane(cfg.ground_plane, bottom_frac=cfg.ground_plane_bottom, tophat=cfg.ground_plane_tophat,
                              fallback=cfg.ground_plane_fallback) if cfg.ground_plane > 0 else None
            roadpx = RoadParallax() if cfg.road_px else None
            boxchk = BoxBottom() if cfg.box_check else None
        ext.push(fr.pose_ts_ns * 1e-9, fr.T_ref_ego)
        if roadpx is not None:
            roadpx.push_pose(fr)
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
        capture_ts = None
        if cfg.timing.out in ('lagstatic', 'exposure'):
            # static camera (ego speed from the last two distinct released poses < 1 m/s): the filter treats each image
            # as taken at its frame time, but it was captured last_lag_ns earlier (M02 / S01 / S02: median 52 ms,
            # -80..+80; a repeated image keeps the lag of its capture). The reported position is extrapolated with the
            # object's velocity by that lag. Pose and filter are unchanged, so the activity decisions are identical.
            t_out, T_out = fr.timestamp_ns + (last_lag_ns if v_ego < 1.0 else 0), fr.T_ref_ego
            use_static_time = v_ego < 1.0 if ext.xi is not None else cfg.timing.assume_static_start
            if cfg.timing.out == 'exposure' and use_static_time:
                # The range gate still uses lagstatic. Only the position sent to the writer changes.
                capture_ts = fr.camera_timestamp_ns
            elif cfg.lift.report_scatter or cfg.noise.report_lat != 1.:
                # Moving ego: evaluate the uncertainty model with the original, frame-time geometry.
                capture_ts = fr.timestamp_ns
        elif cfg.timing.out == 'frame':
            t_out, T_out = fr.timestamp_ns, ext.at(fr.timestamp_ns * 1e-9)
        elif cfg.timing.out == 'cam':
            t_out, T_out = fr.camera_timestamp_ns, ext.at(fr.camera_timestamp_ns * 1e-9)
        else:
            t_out, T_out = fr.timestamp_ns, fr.T_ref_ego
        R, t = fr.calib.T_cam_ego[:3, :3], fr.calib.T_cam_ego[:3, 3]
        cam_c = -R.T @ t
        # static-ego lift only with a known ego speed (frame 0 of a moving sequence has no twist yet)
        static_lift = cfg.lift_static is not None and ext.xi is not None and v_ego < 1.0
        lp = cfg.lift_static if static_lift else cfg.lift
        if plane is not None and ext.xi is not None and v_ego < 1.0:
            # static camera: images up to this frame only; the estimate is made once, at the n-th distinct image
            done = plane.info is not None
            plane.push(fr.image_path, fr.calib, duplicate=fr.duplicate)
            if not done and plane.info is not None:
                print(f'[road_plane] {seq} frame {fr.index}: {plane.info}', flush=True)
            if plane.normal() is not None:
                lp = replace(lp, ground_n=tuple(float(v) for v in plane.normal()))
        fg = cfg.flow_geom if cfg.flow_geom is not None else lp.geom
        lab = seg.get(fr.id) if seg is not None else None
        surface = None
        if cfg.metric_grid:
            fixed = static_lift and lp.ground_n is not None and v_ego < .05
            if not fixed:
                fixed_surface = None
            if not fr.duplicate:
                surface = MetricSurface(fr.calib, lp.ground_n, cfg.metric_grid)
                surface.observe(lab, depth.get(fr.id) if depth is not None else None, fixed_surface)
                if fixed and surface.ready:
                    fixed_surface = surface
        if contact is not None:
            contact.begin(fr, plane, lab, lp.ground_n is not None)
        raw = dets[fr.id]
        extra = vision.read(fr) if vision else None
        if cfg.fusion:
            raw = supplement(raw, extra['boxes'], cfg.tracker.low_score, cfg.tracker.high_score, cfg.fusion)
        scooter_map = scooter_depth[fr.id] if scooter_depth is not None else None
        if scooter_map is not None and scooter_map.shape != depth[fr.id].shape:
            raise ValueError(f'Depth maps differ in shape at {fr.id}')
        sample = None
        if cfg.instance_depth:
            sample = instance_sampler(extra, depth[fr.id], fr.calib, cfg.instance_depth, scooter_map)
        meas = lift_frame(raw, fr.calib, depth.get(fr.id) if depth is not None else None, lp, selfcal,
                          depth_pro.get(fr.id) if depth_pro is not None else None, cuebias=cuebias, labels=lab,
                          instance_sample=sample, scooter_map=scooter_map, contact=contact, surface=surface)
        road_rows, out_shift = [], None
        if roadpx is not None:
            road_rows, out_shift = road_corrections(roadpx, fr, raw, lab, meas, lp, cfg, cam_c)
        t1 = time.perf_counter()
        fe = flow.get(fr.id) if flow is not None else None
        tdets = [(m.cls, m.xyz, m.score, meas_cov(m.xyz, cam_c, m.rel_sig, cfg.noise), m.box, m.rider,
                  road_share(lab, m.box, fr.calib.width),
                  flow_feature(fe, m.box, (m.zc - fg[m.cls].b_net) / fg[m.cls].s_net,
                               float(np.interp(m.zc, *fg[m.cls].sig_net)), net_err_band(m.cls, m.zc)),
                  m.ray_var_scale, report_lat_scale(m, cfg, fr.calib)) for m in meas]
        if cfg.tracker.reid:
            features = descriptors(extra)
            tdets = [det + (features.get(tuple(det[4])),) for det in tdets]
        cam = (fr.calib.T_cam_ego, fr.calib.K, fr.calib.D)
        geometry = {}
        if memory is not None and not fr.duplicate:
            memory.begin(fr, poses, raw, lab, meas, lp.ground_n, lp.geom['Scooter'].h_ground)
            geometry['rider_memory'] = memory
        if cfg.heading_cues:
            geometry['heading_weights'] = [
                m.ground_weight + (m.net_weight if cfg.heading_cues == 'surface' else 0.) for m in meas]
        if lp.occ_report or surface is not None:
            geometry['report_xyz'] = [m.xyz_report for m in meas]
        if cfg.tracker.rider_kerb > 0:
            geometry['kerb_sides'] = [kerb_sides(lab, m.box, fr.calib.width) for m in meas]
        if cfg.tracker.rider_kerb_line and not static_lift:
            lines = KerbLines(fr.calib, lab, lp.geom['Car'].h_ground) if not fr.duplicate else None
            geometry['kerb_in'] = [lines.inside(m.xyz[0], m.xyz[1]) if lines is not None and m.cls == 'Scooter'
                                   else None for m in meas]
        if cfg.tracker.car_geometry and static_lift:
            geometry['car_net_weights'] = [m.net_weight for m in meas]
            if cfg.tracker.car_occlusion and lp.ground_n is not None and not fr.duplicate:
                geometry['grid_frame'] = GridFrame(fr, lp.ground_n, lp.geom['Car'].h_ground,
                                                   lab, meas, cfg.tracker.car_occlusion)
                geometry['grid_frame'].plane_info = plane.info
        elif (cfg.tracker.moving_grid and cfg.tracker.car_occlusion and not static_lift
              and not fr.duplicate and lab is not None):
            # Moving ego: no static background to measure the road, so use this frame's nominal ego ground plane.
            normal = lp.ground_n if lp.ground_n is not None else tuple(float(v) for v in R[:, 2])
            geometry['grid_frame'] = GridFrame(fr, normal, lp.geom['Car'].h_ground, lab, meas,
                                               cfg.tracker.car_occlusion)
            geometry['grid_frame'].plane_info = None
        if out_shift is not None and cfg.road_px != 'measure':
            geometry['out_shift'] = out_shift
        box_rows = boxchk.frame(fr, lab, meas, depth.get(fr.id) if depth is not None else None, lp) \
            if boxchk is not None else None
        if cfg.out_dyn:
            geometry['out_alt'] = [dyn_offset(m, r, lp, cam_c, cfg.out_dyn) for m, r in zip(meas, box_rows)]
        if cfg.out_cues:
            geometry['out_alt'] = [alt_offset(m, cfg.out_cues, lp, cam_c) for m in meas]
        out = tracker.step(t_meas, T_meas, tdets, duplicate=fr.duplicate, cam=cam, out_pose=T_out, out_ts_ns=t_out,
                           capture_ts_ns=capture_ts, **geometry)
        if roadpx is not None:
            written = {k: (tid, sh) for k, tid, sh in tracker.shift_log}
            for row in road_rows:
                tid, sh = written.get(row['det'], (None, None))
                row.update(out_id=tid, out_dx=None if sh is None else float(sh[0]),
                           out_dy=None if sh is None else float(sh[1]), out_dz=None if sh is None else float(sh[2]))
        if gap is not None:
            out = gap.apply(fr, depth[fr.id], lab, tracker, out)
        t2 = time.perf_counter()
        timing = dict(lift_ms=1e3 * (t1 - t0), track_ms=1e3 * (t2 - t1))
        if memory is not None and not fr.duplicate:
            timing['rider_events'] = memory.events
        if roadpx is not None:
            timing['road_rows'] = road_rows
        if cfg.tracker.layer_trace:
            timing['layer_rows'] = layer_rows(fr, meas, tracker.layer_log, t_meas)
        if box_rows is not None:
            timing['box_rows'] = box_rows
        yield fr, meas, out, timing
