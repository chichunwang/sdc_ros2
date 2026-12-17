"""Causal multi-frame road geometry for the ground cue (moving ego, Track02).

Hypothesis: while the camera moves, the parallax of static road texture between two exposures measures the road
surface around a vehicle's contact point. The ground cue intersects the contact ray with a fixed nominal plane;
the measured local surface gives a correction to that cue only.

Per frame, using only the current and earlier frames:
1. Exposure poses. The distinct released ego poses seen so far are interpolated at a past exposure time when two
   of them bracket it, or extrapolated with the last body twist (at most `max_extrap` s) for the latest exposure.
2. One history exposure within `window` s is chosen: the oldest whose pose baseline lies in [b_min, b_max] m.
3. The history image is warped into the current view through the nominal road plane, so road texture keeps its
   scale. Road corners (semantic road, eroded, outside object boxes) get correspondences from dense DIS flow
   (pass 1, coarse), a plane and rotation are fitted, the history image is warped again with that fit and the
   corners are tracked with tight bidirectional LK (pass 2).
4. Fit: plane w (w . X = -1 in the current camera) and a small relative-rotation correction, soft-L1 loss. On Dev
   the baseline from poses at the camera timestamps is off by up to ~20 % between adjacent exposures (camera
   timestamp jitter), so its magnitude is not trusted: |w| absorbs it and only the direction of w is used. The
   metric reference is the camera clearance CLEARANCE of the fitted road plane.
   The reference plane is then refitted (rotation fixed) to the road 3-15 m ahead, where the camera clearance
   holds; far relief is measured against its extension.
5. For one contact pixel, the road points around it fit a 1-D relative height offset of the reference plane. Each
   of two held-out halves must reproject better than the nominal plane, otherwise the correction is zero.

The correction is an optical-depth difference between the local plane and the nominal plane at the same height
reference (CLEARANCE), so the class-specific contact offsets of the ground cue are untouched.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import inv_T
from .metric_surface import CLEARANCE

ROAD = 0


def _distort(xn, D):
    """Normalised (undistorted) coordinates -> distorted normalised coordinates, plumb_bob."""
    k1, k2, p1, p2, k3 = (list(np.ravel(D)) + [0.] * 5)[:5]
    x, y = xn[..., 0], xn[..., 1]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack((xd, yd), axis=-1)


def _pixels(X, K, D):
    """Camera points (..., 3) -> distorted pixels (..., 2); nan behind the camera."""
    z = X[..., 2]
    with np.errstate(invalid='ignore', divide='ignore'):
        xn = X[..., :2] / z[..., None]
    uv = _distort(xn, D)
    out = np.stack((K[0, 0] * uv[..., 0] + K[0, 2], K[1, 1] * uv[..., 1] + K[1, 2]), axis=-1)
    out[z <= .1] = np.nan
    return out


def _undistort(K, D, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, K, D)[:, 0]


def _bilinear(img, pts):
    """Sample a float map at sub-pixel points (x, y); nan outside."""
    h, w = img.shape
    x, y = pts[:, 0], pts[:, 1]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    out = np.full(len(pts), np.nan)
    x0, y0, ax, ay = x0[ok], y0[ok], x[ok] - x0[ok], y[ok] - y0[ok]
    out[ok] = ((1 - ay) * ((1 - ax) * img[y0, x0] + ax * img[y0, x0 + 1])
               + ay * ((1 - ax) * img[y0 + 1, x0] + ax * img[y0 + 1, x0 + 1]))
    return out


class _PoseBuffer:
    """Distinct released ego poses seen so far (latest few seconds only)."""

    def __init__(self, keep_s=3.0, max_gap=0.25, max_extrap=0.2):
        self.t, self.T = [], []
        self.keep_s, self.max_gap, self.max_extrap = keep_s, max_gap, max_extrap

    def push(self, t_s, T):
        if self.t and abs(t_s - self.t[-1]) < 1e-6:
            return
        if self.t and t_s < self.t[-1]:
            raise ValueError('Pose time went backwards')
        self.t.append(float(t_s))
        self.T.append(np.asarray(T, float))
        while len(self.t) > 2 and self.t[-1] - self.t[0] > self.keep_s:
            self.t.pop(0)
            self.T.pop(0)

    def at(self, t_s):
        """Pose at an exposure time: interpolation between two seen poses or bounded extrapolation."""
        t = self.t
        if len(t) < 2 or t_s < t[0]:
            return None
        k = int(np.searchsorted(t, t_s))
        if k < len(t):
            a, b = k - 1, k
            if t[b] - t[a] > self.max_gap:
                return None
            s = (t_s - t[a]) / (t[b] - t[a])
        else:
            a, b = len(t) - 2, len(t) - 1
            if t_s - t[b] > self.max_extrap or t[b] - t[a] > self.max_gap:
                return None
            s = (t_s - t[a]) / (t[b] - t[a])
        Ta, Tb = self.T[a], self.T[b]
        D = inv_T(Ta) @ Tb
        out = np.eye(4)
        out[:3, :3] = Ta[:3, :3] @ Rotation.from_rotvec(s * Rotation.from_matrix(D[:3, :3]).as_rotvec()).as_matrix()
        out[:3, 3] = Ta[:3, 3] + s * (Tb[:3, 3] - Ta[:3, 3])
        return out


class RoadParallax:
    """Per-sequence state. Call push_pose and begin for every frame in order, then delta per detection."""

    def __init__(self, *, window=1.0, b_min=2.0, b_max=6.0, sens_min=0.1, min_global=40, max_global_px=1.0,
                 min_local=12, rel_max=0.25, y0=300, sig_rot=.01, pass2='dis', near_max=15., min_near=15):
        self.poses = _PoseBuffer()
        self.hist = []
        self.window, self.b_min, self.b_max = window, b_min, b_max
        self.sens_min, self.min_global, self.max_global_px = sens_min, min_global, max_global_px
        self.min_local, self.rel_max, self.y0, self.sig_rot = min_local, rel_max, y0, sig_rot
        self.pass2, self.near_max, self.min_near = pass2, near_max, min_near
        self._rays = self._depth = None
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.state = None
        self.frame_diag = {}

    # ---------------------------------------------------------------- per frame
    def push_pose(self, fr):
        self.poses.push(fr.pose_ts_ns * 1e-9, fr.T_ref_ego)

    def _ray_grid(self, calib):
        key = (calib.K.tobytes(), calib.D.tobytes(), calib.width, calib.height, self.y0)
        if self._rays is None or self._rays[0] != key:
            vv, uu = np.mgrid[self.y0:calib.height, 0:calib.width]
            xy = _undistort(calib.K, calib.D, np.column_stack((uu.ravel(), vv.ravel())).astype(np.float64))
            rays = np.column_stack((xy, np.ones(len(xy)))).reshape(calib.height - self.y0, calib.width, 3)
            self._rays = (key, rays)
        return self._rays[1]

    def _nominal_depth(self, calib):
        key = (calib.K.tobytes(), calib.D.tobytes(), calib.T_cam_ego.tobytes(), calib.width, calib.height)
        if self._depth is None or self._depth[0] != key:
            rays = self._ray_grid(calib)
            den = rays @ calib.T_cam_ego[:3, :3][:, 2]
            lam = np.full(den.shape, np.nan)
            np.divide(-CLEARANCE, den, where=den < -1e-4, out=lam)
            depth = np.full((calib.height, calib.width), np.nan)
            depth[self.y0:] = lam
            self._depth = (key, depth)
        return self._depth[1]

    def _road_mask(self, calib, lab, boxes):
        H, W = calib.height, calib.width
        mask = cv2.erode((lab == ROAD).astype(np.uint8), np.ones((11, 11), np.uint8))
        depth = self._nominal_depth(calib)
        mask &= ((depth >= 3) & (depth <= 60)).astype(np.uint8)
        mask[:self.y0] = 0
        mask[int(.95 * H):] = 0
        for x1, y1, x2, y2 in boxes:
            pad = .1 * (x2 - x1)
            mask[max(0, int(y1 - pad)):min(H, int(y2 + pad) + 1), max(0, int(x1 - pad)):min(W, int(x2 + pad) + 1)] = 0
        return mask

    def begin(self, fr, labels, boxes):
        """Measure the road for the current exposure. boxes: object boxes (x1, y1, x2, y2) never used as road."""
        self.state = None
        self.frame_diag = dict(reason='duplicate' if fr.duplicate else 'no_history')
        if fr.duplicate:                         # a repeated image carries no new exposure
            return
        calib = fr.calib
        gray = cv2.imread(str(fr.image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None or labels is None:
            self.frame_diag['reason'] = 'no_image'
            return
        lab = cv2.resize(labels, (calib.width, calib.height), interpolation=cv2.INTER_NEAREST)
        t_cap = fr.camera_timestamp_ns * 1e-9
        entry = dict(t=t_cap, gray=gray, lab=lab, index=fr.index)
        T_now = self.poses.at(t_cap)
        hist = [h for h in self.hist if 0 < t_cap - h['t'] <= self.window]
        self.hist = hist + [entry]
        if T_now is None:
            self.frame_diag['reason'] = 'pose'
            return
        Tci = inv_T(calib.T_cam_ego)
        cam_now = T_now @ Tci
        pick = None
        for h in hist:                           # oldest first: the largest baseline that still qualifies
            T_old = self.poses.at(h['t'])
            if T_old is None:
                continue
            rel = inv_T(T_old @ Tci) @ cam_now     # current camera -> history camera
            b = float(np.linalg.norm(rel[:3, 3]))
            if self.b_min <= b <= self.b_max:
                pick = (h, rel, b)
                break
        if pick is None:
            self.frame_diag['reason'] = 'baseline'
            return
        h, rel, b = pick
        self.frame_diag = dict(reason='ok', hist_index=h['index'], dt=t_cap - h['t'], baseline=b)
        self._measure(calib, gray, self._road_mask(calib, lab, boxes), h, rel)

    def _warp(self, calib, old, R, t, w):
        """History image warped into the current view through the plane w . X = -1 (current camera)."""
        rays = self._ray_grid(calib)
        den = rays @ w
        lam = np.full(den.shape, np.nan)
        np.divide(-1., den, where=den < -1e-6, out=lam)
        lam[(lam <= 0) | (lam > 80)] = np.nan
        uv = _pixels((rays * lam[..., None]) @ R.T + t, calib.K, calib.D).astype(np.float32)
        H, W = calib.height, calib.width
        mapx = np.full((H, W), -1, np.float32)
        mapy = np.full((H, W), -1, np.float32)
        good = np.isfinite(uv).all(axis=-1)
        mapx[self.y0:][good] = uv[..., 0][good]
        mapy[self.y0:][good] = uv[..., 1][good]
        warped = cv2.remap(old, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return warped, mapx, mapy

    @staticmethod
    def _to_history(q, mapx, mapy, hlab, ok):
        """Warped-view pixels -> history-image pixels; keep those that land on history road."""
        H, W = hlab.shape
        qs = np.column_stack((_bilinear(mapx, q), _bilinear(mapy, q)))
        ok = ok & np.isfinite(qs).all(axis=1)
        qi = np.nan_to_num(qs).round().astype(int)
        ok &= (qi[:, 0] >= 0) & (qi[:, 0] < W) & (qi[:, 1] >= 0) & (qi[:, 1] < H)
        ok[ok] &= hlab[qi[ok, 1], qi[ok, 0]] == ROAD
        return qs, ok

    def _dense(self, gray, warped, p, fb=1.):
        """Dense DIS flow current -> warped, forward-backward checked at the corners."""
        y0 = self.y0
        a, b = gray[y0:], warped[y0:]
        fwd = self._dis.calc(a, b, None)
        bwd = self._dis.calc(b, a, None)
        pr = p - [0., y0]
        f = np.column_stack((_bilinear(fwd[..., 0], pr), _bilinear(fwd[..., 1], pr)))
        g = pr + f
        back = np.column_stack((_bilinear(bwd[..., 0], g), _bilinear(bwd[..., 1], g)))
        ok = np.isfinite(f).all(axis=1) & np.isfinite(back).all(axis=1)
        ok[ok] &= np.linalg.norm(f[ok] + back[ok], axis=1) < fb
        return p + np.nan_to_num(f), ok

    @staticmethod
    def _lk(gray, warped, p, levels):
        """Tight bidirectional LK in the re-warped view."""
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01)
        P = p.astype(np.float32).reshape(-1, 1, 2)
        q, st, _ = cv2.calcOpticalFlowPyrLK(gray, warped, P, None, winSize=(21, 21), maxLevel=levels, criteria=crit)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(warped, gray, q, None, winSize=(21, 21), maxLevel=levels,
                                                criteria=crit)
        q, back = q[:, 0].astype(float), back[:, 0]
        ok = (st[:, 0] > 0) & (st2[:, 0] > 0) & (np.linalg.norm(p - back, axis=1) < .5) \
            & (np.linalg.norm(q - p, axis=1) < 8)
        return q, ok

    def _fit(self, r, v, R0, t, w_init, rot_init, w_prior, f):
        """Plane w and rotation correction; the translation magnitude is absorbed in |w| (scale-free)."""
        sig_rot, sig_w = self.sig_rot, .03 * np.linalg.norm(w_prior)

        def residual(x):
            Hm = Rotation.from_rotvec(x[3:]).as_matrix() @ R0 - np.outer(t, x[:3])
            Y = r @ Hm.T
            e = (Y[:, :2] / Y[:, 2:] - v) * f
            # weak priors on the direction of w only (roll / pitch of the road relative to the ego up axis)
            dirn = x[:3] / np.linalg.norm(x[:3]) * np.linalg.norm(w_prior) - w_prior
            return np.r_[e.ravel(), x[3:] / sig_rot, dirn[[0, 2]] / sig_w]

        sol = least_squares(residual, np.r_[w_init, rot_init], loss='soft_l1', f_scale=1., max_nfev=60)
        px = np.linalg.norm(residual(sol.x)[:-5].reshape(-1, 2), axis=1)
        return sol.x[:3], sol.x[3:], px

    def _measure(self, calib, gray, mask, h, rel):
        K, D = calib.K, calib.D
        R0, t = rel[:3, :3], rel[:3, 3]
        f = float(K[0, 0])
        n0 = calib.T_cam_ego[:3, :3][:, 2]           # nominal road normal (ego up) in the camera
        d0 = CLEARANCE
        w0 = n0 / d0
        corners = cv2.goodFeaturesToTrack(gray, 1500, .001, 7, mask=mask, blockSize=5)
        if corners is None or len(corners) < self.min_global:
            self.frame_diag['reason'] = 'few_corners'
            return
        corners = corners[:, 0].astype(float)
        # pass 1: nominal plane and pose rotation, dense flow
        warped, mapx, mapy = self._warp(calib, h['gray'], R0, t, w0)
        q, ok = self._dense(gray, warped, corners)
        qs, ok = self._to_history(q, mapx, mapy, h['lab'], ok)
        self.frame_diag['tracked1'] = int(ok.sum())
        if ok.sum() < self.min_global:
            self.frame_diag['reason'] = 'few_tracked'
            return
        r = np.column_stack((_undistort(K, D, corners[ok]), np.ones(int(ok.sum()))))
        w, rot, _ = self._fit(r, _undistort(K, D, qs[ok]), R0, t, w0, np.zeros(3), w0, f)
        # pass 2: re-warp with the fitted plane and rotation; the residual flow is now only the relief
        warped, mapx, mapy = self._warp(calib, h['gray'], Rotation.from_rotvec(rot).as_matrix() @ R0, t, w)
        if self.pass2 == 'dis':
            q, ok = self._dense(gray, warped, corners, .5)
            ok &= np.linalg.norm(q - corners, axis=1) < 8
        else:
            q, ok = self._lk(gray, warped, corners, int(self.pass2[-1]))
        qs, ok = self._to_history(q, mapx, mapy, h['lab'], ok)
        self.frame_diag['tracked'] = int(ok.sum())
        if ok.sum() < self.min_global:
            self.frame_diag['reason'] = 'few_tracked'
            return
        self._solve(calib, corners[ok], qs[ok], rel, w, rot)

    def _solve(self, calib, p, qs, rel, w_init, rot_init):
        """Final fit from current-image pixels p and history-image pixels qs; sets the per-frame state."""
        K, D = calib.K, calib.D
        R0, t = rel[:3, :3], rel[:3, 3]
        f = float(K[0, 0])
        n0 = calib.T_cam_ego[:3, :3][:, 2]
        d0 = CLEARANCE
        w0 = n0 / d0
        r = np.column_stack((_undistort(K, D, p), np.ones(len(p))))
        v = _undistort(K, D, qs)
        w, rot, px = self._fit(r, v, R0, t, w_init, rot_init, w0, f)
        inl = px < 1.5
        med = float(np.median(px[inl])) if inl.any() else np.inf
        scale = float(np.linalg.norm(w)) * d0        # translation magnitude relative to the pose baseline
        ng = w / np.linalg.norm(w)
        self.frame_diag.update(inliers=int(inl.sum()), global_px=med, scale=scale,
                               pitch_deg=float(np.degrees(np.arcsin(np.clip(np.cross(n0, ng)[0], -1, 1)))),
                               roll_deg=float(np.degrees(np.arcsin(np.clip(np.cross(n0, ng)[2], -1, 1)))),
                               rot_deg=float(np.degrees(np.linalg.norm(rot))))
        if inl.sum() < self.min_global or med > self.max_global_px:
            self.frame_diag['reason'] = 'global_fit'
            return
        Rce, tce = calib.T_cam_ego[:3, :3], calib.T_cam_ego[:3, 3]
        lam0 = -d0 / (r @ n0)
        ego = (r * lam0[:, None] - tce) @ Rce
        # Reference plane: the road near the car (3-15 m ahead), where the camera clearance d0 holds. The rotation
        # stays the one of the global fit; far relief is then measured against this plane's extension.
        Rc = Rotation.from_rotvec(rot).as_matrix() @ R0
        near = inl & (ego[:, 0] >= 3.) & (ego[:, 0] <= self.near_max)
        self.frame_diag['n_near'] = int(near.sum())
        if near.sum() < self.min_near:
            self.frame_diag['reason'] = 'near_fit'
            return

        def plane_residual(x):
            Y = r[near] @ (Rc - np.outer(t, x)).T
            return ((Y[:, :2] / Y[:, 2:] - v[near]) * f).ravel()

        w = least_squares(plane_residual, w, loss='soft_l1', f_scale=1., max_nfev=40).x
        ng = w / np.linalg.norm(w)
        self.frame_diag.update(near_px=float(np.median(np.linalg.norm(plane_residual(w).reshape(-1, 2), axis=1))),
                               scale=float(np.linalg.norm(w)) * d0,
                               pitch_deg=float(np.degrees(np.arcsin(np.clip(np.cross(n0, ng)[0], -1, 1)))),
                               roll_deg=float(np.degrees(np.arcsin(np.clip(np.cross(n0, ng)[2], -1, 1)))))
        lam_r = -d0 / np.minimum(r @ ng, -1e-6)
        ego = (r * lam_r[:, None] - tce) @ Rce
        # Everything below is in the fit's own units: the near plane is the reference at clearance d0.
        self.state = dict(K=K, D=D, f=f, R=Rc, t=t, n0=n0, d0=d0, ng=ng, wg=np.linalg.norm(w), r=r[inl], v=v[inl],
                          p=p[inl], q=qs[inl], ego=ego[inl], Rce=Rce, tce=tce, width=calib.width,
                          height=calib.height)

    # ---------------------------------------------------------------- per detection
    def _reproj(self, r, v, n, rel):
        """Reprojection error (px) of road points for the plane with normal n at rel x the reference height."""
        s = self.state
        w = n * s['wg'] / rel
        Y = r @ (s['R'] - np.outer(s['t'], w)).T
        return np.linalg.norm(Y[:, :2] / Y[:, 2:] - v, axis=1) * s['f']

    def _fit_offset(self, r, v):
        """Relative height offset of the global plane (1-D robust fit, Huber 1 px)."""
        grid = np.arange(-.25, .2501, .0025)
        cost = []
        for dd in grid:
            e = self._reproj(r, v, self.state['ng'], 1. + dd)
            cost.append(np.where(e < 1., .5 * e * e, e - .5).sum())
        return float(grid[int(np.argmin(cost))])

    def delta(self, box, boxes, border=3.0):
        """Optical-depth correction of the ground cue at this box's contact pixel, and a diagnostics dict."""
        diag = dict(self.frame_diag)
        if self.state is None:
            return 0., diag
        s = self.state
        x1, y1, x2, y2 = box
        if y2 >= s['height'] - border or x1 <= border or x2 >= s['width'] - border:
            diag['reason'] = 'cut'
            return 0., diag
        u = .5 * (x1 + x2)
        for b in boxes:
            if b is box or tuple(b) == tuple(box):
                continue
            if b[0] <= u <= b[2] and b[1] <= y2 < b[3] - 2:
                diag['reason'] = 'occluded'
                return 0., diag
        r = np.r_[_undistort(s['K'], s['D'], [[u, y2]])[0], 1.]
        n0, d0, ng = s['n0'], s['d0'], s['ng']
        z0 = -d0 / float(r @ n0) if r @ n0 < -1e-4 else np.nan
        if not np.isfinite(z0) or z0 <= 0:
            diag['reason'] = 'horizon'
            return 0., diag
        X0 = r * z0
        # neighbourhood centre: the contact on the reference plane (the nominal plane can be metres off far away)
        zr = -d0 / float(r @ ng) if r @ ng < -1e-4 else np.nan
        if not np.isfinite(zr) or zr <= 0:
            diag['reason'] = 'horizon'
            return 0., diag
        e_ego = (r * zr - s['tce']) @ s['Rce']
        # parallax sensitivity: shift in the history image for a 1 % depth change
        P = _pixels(np.array([X0, 1.01 * X0]) @ s['R'].T + s['t'] * s['wg'] * d0, s['K'], s['D'])
        sens = float(np.linalg.norm(P[1] - P[0]))
        diag.update(z0=z0, z_ref=zr, x0=float(e_ego[0]), y0=float(e_ego[1]), sens=sens)
        if not np.isfinite(sens) or sens < self.sens_min:
            diag['reason'] = 'parallax'
            return 0., diag
        ego = s['ego']
        # a few vehicle lengths around the contact, wider far away where road points thin out
        near = (abs(ego[:, 0] - e_ego[0]) <= max(4., .25 * e_ego[0])) & (abs(ego[:, 1] - e_ego[1]) <= 5.)
        idx = np.flatnonzero(near)
        diag['n_local'] = int(len(idx))
        if len(idx) < self.min_local:
            diag['reason'] = 'few_local'
            return 0., diag
        ex = ego[idx]
        diag.update(span_x=float(np.ptp(ex[:, 0])), span_y=float(np.ptp(ex[:, 1])))
        if not ex[:, 0].min() <= e_ego[0] <= ex[:, 0].max():
            diag['reason'] = 'extrapolate'
            return 0., diag
        if np.ptp(ex[:, 0]) < 2. and np.ptp(ex[:, 1]) < 1.5:
            diag['reason'] = 'narrow'
            return 0., diag
        r_l, v_l = s['r'][idx], s['v'][idx]
        halves = (np.arange(len(idx)) % 2 == 0, np.arange(len(idx)) % 2 == 1)
        old, new = [], []
        for a, b in (halves, halves[::-1]):
            dd = self._fit_offset(r_l[a], v_l[a])
            new.append(float(np.median(self._reproj(r_l[b], v_l[b], ng, 1. + dd))))
            old.append(float(np.median(self._reproj(r_l[b], v_l[b], n0, 1.))))
        dd = self._fit_offset(r_l, v_l)
        dl = d0 * (1. + dd)
        zl = -dl / float(r @ ng) if r @ ng < -1e-4 else np.nan
        dz = zl - z0
        diag.update(err_old=float(np.mean(old)), err_new=float(np.mean(new)), offset=dd, d_local=dl, z_local=zl,
                    dz_raw=dz)
        if not all(n < o for n, o in zip(new, old)):
            diag['reason'] = 'no_gain'
            return 0., diag
        if not np.isfinite(dz) or abs(dz) > self.rel_max * z0:
            diag['reason'] = 'implausible'
            return 0., diag
        diag['reason'] = 'applied'
        return float(dz), diag
