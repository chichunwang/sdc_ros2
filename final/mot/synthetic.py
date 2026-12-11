"""Synthetic street scenes for testing the tracking back end before real data is available.

A straight road along world +x. Objects: moving cars / scooters in both directions, a car that
stops temporarily (IGNORE while stopped), and parked cars / scooters at the kerbs (EXCLUDED, i.e.
not in GT but still seen by the detector -> they are FP if output).
Detections mimic a monocular 3D front end: per-object AR(1) noise that is largest along the camera
ray and grows with range, misses, low-score clutter, class flips and duplicated images.
Everything is seeded and deterministic.
"""
import numpy as np

from .geometry import R_CAM_EGO_FORWARD, in_scope, inv_T, make_T, transform, yaw_matrix

GROUND_Z = -1.7          # world ground height (ego origin ~1.7 m above the road)
CENTER_HEIGHT = dict(Car=0.75, Scooter=0.6)


def default_camera():
    K = np.array([[1100.0, 0.0, 720.0], [0.0, 1100.0, 464.0], [0.0, 0.0, 1.0]])
    cam_pos_ego = np.array([1.0, 0.0, -0.2])
    T_cam_ego = make_T(R_CAM_EGO_FORWARD, -R_CAM_EGO_FORWARD @ cam_pos_ego)
    return dict(K=K, T_cam_ego=T_cam_ego, cam_pos_ego=cam_pos_ego)


class _Obj:
    def __init__(self, oid, cls, x0, y, v, stop=None, wobble=0.0, phase=0.0):
        self.oid, self.cls, self.x0, self.y, self.v = oid, cls, x0, y, v
        self.stop, self.wobble, self.phase = stop, wobble, phase

    def state(self, t):
        """World position and speed at time t."""
        if self.stop is None:
            x, speed = self.x0 + self.v * t, abs(self.v)
        else:  # decelerate to 0 at t1, wait, accelerate back (piecewise constant accel)
            t1, wait, ramp = self.stop
            v = self.v
            if t < t1 - ramp:
                x, speed = self.x0 + v * t, abs(v)
            elif t < t1:
                tau = t - (t1 - ramp)
                x = self.x0 + v * (t1 - ramp) + v * tau - 0.5 * v / ramp * tau ** 2
                speed = abs(v - v / ramp * tau)
            elif t < t1 + wait:
                x, speed = self.x0 + v * (t1 - ramp) + 0.5 * v * ramp, 0.0
            elif t < t1 + wait + ramp:
                tau = t - t1 - wait
                x = self.x0 + v * (t1 - ramp) + 0.5 * v * ramp + 0.5 * v / ramp * tau ** 2
                speed = abs(v / ramp * tau)
            else:
                tau = t - t1 - wait - ramp
                x = self.x0 + v * (t1 - ramp) + v * ramp + v * tau
                speed = abs(v)
        y = self.y + self.wobble * np.sin(0.8 * t + self.phase)
        return np.array([x, y, GROUND_Z + CENTER_HEIGHT[self.cls]]), speed


def _scene_objects(rng, ego_travel):
    objs = []
    span = (-80.0, ego_travel + 160.0)
    oid = 0

    def add(*a, **k):
        nonlocal oid
        objs.append(_Obj(oid, *a, **k))
        oid += 1

    for _ in range(12):   # same-direction cars (ego lane and the lane to the left)
        add('Car', rng.uniform(*span), rng.choice([0.0, 3.5]), rng.uniform(4, 12))
    for _ in range(8):    # oncoming cars
        add('Car', rng.uniform(*span), rng.choice([7.0, 10.5]), -rng.uniform(6, 12))
    for _ in range(14):   # scooters near the right kerb, weaving slightly
        add('Scooter', rng.uniform(*span), rng.uniform(-3.5, -1.5), rng.uniform(4, 9),
            wobble=0.4, phase=rng.uniform(0, 6.28))
    for _ in range(4):    # oncoming scooters
        add('Scooter', rng.uniform(*span), rng.uniform(11.5, 12.5), -rng.uniform(4, 8),
            wobble=0.3, phase=rng.uniform(0, 6.28))
    add('Car', 25.0, 3.5, 6.0, stop=(5.0, 4.0, 1.5))   # temporary stop (red light / queue)
    for x in np.arange(span[0], span[1], 9.0):         # parked vehicles at both kerbs
        if rng.random() < 0.6:
            add('Car', x + rng.uniform(-1, 1), -5.5, 0.0)
        if rng.random() < 0.4:
            add('Car', x + rng.uniform(-1, 1), 14.0, 0.0)
        if rng.random() < 0.5:
            for k in range(rng.integers(1, 4)):
                add('Scooter', x + 1.2 * k, -7.0, 0.0)
    return objs


def ego_pose(mode, t, rng=None, jitter=0.0):
    if mode == 'static':
        pos, yaw = np.array([0.0, 0.0, 0.0]), 0.0
    else:
        pos = np.array([8.0 * t, 0.6 * np.sin(0.25 * t), 0.0])
        yaw = np.arctan2(0.6 * 0.25 * np.cos(0.25 * t), 8.0)
    T = make_T(yaw_matrix(yaw), pos)
    if jitter and rng is not None:
        T = T @ make_T(yaw_matrix(rng.normal(0, jitter * 0.02)), rng.normal(0, jitter, 3) * [1, 1, 0.2])
    return T


def simulate(mode='moving', n_frames=200, dt=0.1, seed=0, pose_noise=0.0, dup_prob=0.02, fp_rate=0.4):
    """Return dict(camera, frames). Each frame:
    timestamp_ns, frame_id, T_world_ego (as given to the tracker, may be noisy), T_world_ego_true,
    gt (list of dict id/cls/xyz/status in current-ego frame, EXCLUDED objects omitted),
    dets (list of (cls, xyz_ego, score)), duplicate (bool, image identical to previous).
    """
    rng = np.random.default_rng(seed)
    cam = default_camera()
    objs = _scene_objects(rng, 8.0 * n_frames * dt if mode != 'static' else 0.0)
    ar = {o.oid: np.zeros(3) for o in objs}
    frames, prev_dets = [], []
    for k in range(n_frames):
        t = k * dt
        T_true = ego_pose(mode, t)
        T_given = ego_pose(mode, t, rng, pose_noise) if pose_noise else T_true
        T_ego_world = inv_T(T_true)
        gt, dets = [], []
        for o in objs:
            pw, speed = o.state(t)
            pe = transform(T_ego_world, pw)[0]
            parked = o.v == 0.0
            stopped = o.stop is not None and speed < 0.5
            if not parked:
                gt.append(dict(id=o.oid, cls=o.cls, xyz=pe, status='IGNORE' if stopped else 'TRACK'))
            # detector: sees parked vehicles too
            ray = pe - cam['cam_pos_ego']
            r = np.linalg.norm(ray)
            if not in_scope(cam['K'], cam['T_cam_ego'], pe[None])[0] or r > 85:
                continue
            u = ray / r
            lat = np.cross([0.0, 0.0, 1.0], u)
            lat /= np.linalg.norm(lat)
            up = np.cross(u, lat)
            sig = np.array([0.2 + 0.04 * r, 0.1 + 0.005 * r, 0.1 + 0.005 * r])
            ar[o.oid] = 0.7 * ar[o.oid] + np.sqrt(1 - 0.49) * rng.normal(0, 1, 3)
            e = ar[o.oid] * sig
            if rng.random() > np.clip(0.95 - 0.005 * r, 0.4, 0.95):
                continue
            meas = pe + e[0] * u + e[1] * lat + e[2] * up
            cls = o.cls if rng.random() > 0.03 else ('Scooter' if o.cls == 'Car' else 'Car')
            score = float(np.clip(rng.normal(0.8, 0.1) - 0.004 * r, 0.3, 0.99))
            dets.append((cls, meas, score))
        for _ in range(rng.poisson(fp_rate)):  # clutter
            p = np.array([rng.uniform(5, 70), rng.uniform(-15, 15), GROUND_Z + 0.7])
            if in_scope(cam['K'], cam['T_cam_ego'], p[None])[0]:
                dets.append((rng.choice(['Car', 'Scooter']), p, float(rng.uniform(0.1, 0.5))))
        duplicate = k > 0 and rng.random() < dup_prob
        if duplicate:
            dets = prev_dets
        prev_dets = dets
        frames.append(dict(timestamp_ns=int(round(1e9 * t)) + 1_700_000_000_000_000_000,
                           frame_id='S01_%05d' % k, T_world_ego=T_given, T_world_ego_true=T_true,
                           gt=gt, dets=dets, duplicate=duplicate))
    return dict(camera=cam, frames=frames, mode=mode, seed=seed)
