"""Continuous metric road grid and car contact landmarks for static cameras."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


class RoadGrid:
    """Map distorted pixels to ego metres on the same plane used by lift."""

    def __init__(self, calib, normal, ground_height):
        self.K, self.D = calib.K, calib.D
        self.width, self.height = calib.width, calib.height
        self.R = calib.T_cam_ego[:3, :3]
        self.camera = -self.R.T @ calib.T_cam_ego[:3, 3]
        self.up = self.R.T @ np.asarray(normal, float)
        self.up /= np.linalg.norm(self.up)
        self.distance = ground_height + self.camera[2]
        if self.up[2] < .5 or self.distance <= 0:
            raise ValueError('Invalid road plane')

    def surface(self, xy):
        """3D points at the supplied ego x,y coordinates on the road."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        z = self.camera[2] - (self.distance + (xy-self.camera[:2]) @ self.up[:2]) / self.up[2]
        return np.column_stack((xy, z))

    def project(self, xyz):
        pc = (np.asarray(xyz, float).reshape(-1, 3) - self.camera) @ self.R.T
        uv = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), self.K, self.D)[0][:, 0]
        uv[pc[:, 2] <= .2] = np.nan
        return uv

    def ground(self, pixels):
        uv = np.asarray(pixels, float).reshape(-1, 1, 2)
        xy = cv2.undistortPoints(uv, self.K, self.D)[:, 0]
        ray = np.column_stack((xy, np.ones(len(xy)))) @ self.R
        den = ray @ self.up
        scale = np.full(len(xy), np.nan)
        np.divide(-self.distance, den, where=den < -1e-4, out=scale)
        return self.camera + scale[:, None] * ray

    def lines(self, xlim, ylim, step=1):
        """Sample metric lines densely so distortion is visible near the edges."""
        axes = (xlim, ylim)
        for axis in (0, 1):
            lo, hi = axes[axis]
            t = np.arange(*axes[1-axis], .1)
            for k in np.arange(np.ceil(lo/step)*step, hi+1e-6, step):
                xy = np.column_stack((np.full_like(t, k), t))
                yield axis, k, self.project(self.surface(xy if axis == 0 else xy[:, ::-1]))


@lru_cache(maxsize=96)
def _wheel_template(rx, ry):
    """Dark tyre, lighter hub and road below the contact patch."""
    y, x = np.mgrid[-ry:ry+max(3, ry//3)+1, -rx:rx+1]
    r = np.hypot(x/rx, y/ry)
    template = np.where(r < .55, .45, np.where(r <= 1., -1., .0))
    template[y > ry] = .65
    return cv2.GaussianBlur(template.astype(np.float32), (3, 3), .7)


def wheels(gray, box, blockers, labels, *, rim=False):
    """Find localised rim/tyre/road transitions. No inference under a blocker."""
    l, t, r, b = box
    h = b-t
    if h < 32 or r-l < h or b+6 >= gray.shape[0]:
        return []
    # A 0.6-0.7 m wheel on a nominal 1.6 m car, allowing for foreshortening.
    y0, y1 = max(0, int(b-.65*h)), min(gray.shape[0], int(b+.20*h))
    x0, x1 = max(0, int(l)), min(gray.shape[1], int(np.ceil(r)))
    crop = gray[y0:y1, x0:x1].astype(np.float32)
    sy, sx = labels.shape[0]/gray.shape[0], labels.shape[1]/gray.shape[1]
    candidates = []
    for ry in sorted({round(h*f) for f in (.16, .20, .24)}):
        for rx in (round(.7*ry), ry):
            tpl = _wheel_template(rx, ry)
            if min(np.subtract(crop.shape, tpl.shape)) < 0:
                continue
            corr = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
            maxima = (corr == cv2.dilate(corr, np.ones((5, 5), np.uint8))) & (corr >= .5)
            for j, i in zip(*np.where(maxima)):
                u, v = x0+i+rx, y0+j+2*ry
                if abs(v-b) > .14*h or any(a-rx <= u <= c+rx and d >= v-ry and e <= v
                                           for a, e, c, d in blockers):
                    continue
                # Require a real transition from rubber to visible road.
                s = max(2, rx//2)
                band = gray[:, u-s:u+s+1]
                if band[v+1:v+4].mean() - band[v-3:v].mean() < 15.:
                    continue
                if rim:
                    # A flat dark underbody can resemble the lower half of a
                    # tyre. Require the hub to be brighter than BOTH flanks.
                    cy = v-ry
                    row = gray[cy-ry//3:cy+ry//3+1].astype(float)
                    hub = row[:, u-rx//3:u+rx//3+1].mean()
                    outer = max(row[:,u-rx:u-s].mean(), row[:,u+s+1:u+rx+1].mean())
                    if hub < outer+10.:
                        continue
                road = labels[int((v+2)*sy):int((v+6)*sy)+1, int((u-s)*sx):int((u+s)*sx)+1]
                if not road.size or (road == 0).mean() < .5:
                    continue
                candidates.append((float(corr[j, i]), int(u), int(v)))
    result = []
    for score, u, v in sorted(candidates, reverse=True):
        if all(abs(u-prev[0]) > .35*h for prev in result):
            result.append((u, v, score))
    return sorted(result)



@dataclass
class Reference:
    time: float
    span: float                   # width in pixels times camera depth
    height: float
    offsets: object               # world xy from the two contacts to centre


def wheel_pair(candidates, box, grid):
    """Validate opposite ends of a side view by projected and metric spacing."""
    l, _, r, _ = box
    options = []
    for a in candidates:
        for b in candidates:
            if not (.4*(r-l) < b[0]-a[0] < .8*(r-l) and
                    abs(a[0]+b[0]-l-r) < .25*(r-l)):
                continue
            xy = grid.ground([a[:2], b[:2]])
            if 1.9 <= np.linalg.norm(xy[0]-xy[1]) <= 3.6:
                options.append((a[2]+b[2], a, b))
    return max(options)[1:] if options else ()


def visible_edge(box, expected, blockers):
    """Use only an exposed end when the box has shrunk towards that end."""
    l, _, r, _ = box
    mid, width = expected
    missing = width-(r-l)
    if missing <= 0:
        return None
    tol = .1 * width
    left = any(a-tol <= l <= c+tol for a, _, c, _ in blockers)
    right = any(a-tol <= r <= c+tol for a, _, c, _ in blockers)
    if left == right:
        return None
    u = r-width/2 if left else l+width/2
    return u if abs(u-mid) < .25*width else None


class GridFrame:
    """One distinct image, no sequence-wide state. History lives on each report."""
    def __init__(self, frame, normal, height, labels, measurements, mode):
        self.grid = RoadGrid(frame.calib, normal, height)
        self.time = frame.camera_timestamp_ns * 1e-9
        self.path, self.gray = frame.image_path, None
        self.labels, self.meas, self.mode = labels, measurements, mode
        self.events = {}

    def candidates(self, box, blockers):
        if self.gray is None:
            self.gray = cv2.imread(str(self.path), cv2.IMREAD_GRAYSCALE)
            if self.gray is None:
                raise FileNotFoundError(self.path)
        return wheels(self.gray, box, blockers, self.labels, rim=self.mode in ('bearing', 'guard', 'grid'))

    def correct(self, di, history, z, cov, prior, T_we):
        """Return a replacement reporting observation and its covariance."""
        grid, m = self.grid, self.meas[di]
        l, t, r, b = m.box
        if min(l, t, grid.width-r, grid.height-b) <= 3 or min(r-l, b-t) < 12:
            return z, cov
        R, p = T_we[:3, :3], T_we[:3, 3]
        camera = R @ grid.camera + p
        rotation = grid.R @ R.T
        depth = rotation[2] @ (prior-camera)
        if depth <= 2 or m.zc <= 2:
            return z, cov
        u, v = grid.project([(prior-p) @ R])[0]
        history[:] = [s for s in history if 0 < self.time-s.time <= 1.][-5:]
        ready = len(history) >= 2
        width, height = r-l, b-t
        if ready:
            width, height = np.median([(s.span,s.height) for s in history],axis=0)/depth
        else:
            u, v = .5*(l+r), t+.42*height
        if width <= 0 or height <= 0:
            return z, cov
        bottom = v + .58*height
        # Depth ordering AND a lower contact row prevent a background object
        # from suppressing the foreground vehicle. Test the predicted span too:
        # adjacent boxes may have no overlap after truncation.
        blockers = []
        for i, o in enumerate(self.meas):
            if i == di or o.score < .25 or o.zc >= depth:
                continue
            a, e, c, d = o.box
            if (d > max(b, bottom) + max(3., .05*height) and e < bottom
                    and a <= u+width/2 and c >= u-width/2):
                blockers.append(o.box)
        samples = np.linspace(u-.5*width, u+.5*width, 51)
        mask = np.zeros(len(samples), bool)
        for a, _, c, _ in blockers:
            mask |= (a <= samples) & (samples <= c)
        coverage = float(mask.mean())
        use_wheel = self.mode in ('wheel', 'bearing', 'guard', 'grid')
        pts = self.candidates(m.box, blockers) if use_wheel else []
        event = dict(cover=coverage, expected=[u, bottom, width, height], blocked=blockers,
                     candidates=pts, anchors=[], method='hold', ready=ready, depth=depth)
        self.events[di] = event
        strict = self.mode in ('grid', 'grid_no_wheel')
        if strict and ready and min(u-width/2, grid.width-u-width/2) <= 3:
            # Both a foreground blocker and the frame edge can truncate the
            # silhouette. Neither end is then a reliable width reference.
            event['method'] = 'border'
            return z, cov
        if not blockers:
            if m.score >= .5:
                pair = wheel_pair(pts, m.box, grid)
                offsets = None
                if pair:
                    ground = grid.ground([a[:2] for a in pair]) @ R.T + p
                    offsets = z[:2] - ground[:, :2]
                    event['anchors'] = list(pair)
                history.append(Reference(self.time, (r-l)*m.zc, (b-t)*m.zc, offsets))
                event['method'] = 'clear'
            return z, cov
        if not ready or coverage < .1 or abs((l+r)/2-u) > .65*width:
            return z, cov
        # A hidden bottom biases both ground and apparent height. A nearer
        # surface inside the central patch can also bias monocular depth.
        lost_h = max(0., height-(b-t))
        lost_w = max(0., width-(r-l))
        if strict:
            # Only infer missing extent beyond two standard deviations of
            # projected scale. Include pixel localisation and prior depth.
            rel = max(.03, np.sqrt(max(0., rotation[2] @ cov @ rotation[2])) / depth)
            if lost_w <= 2*np.hypot(width*rel, 2.):
                lost_w = 0.
            if lost_h <= 2*np.hypot(height*rel, 2.):
                lost_h = 0.
            if lost_w == lost_h == 0.:
                return z, cov
        centre_cover = float(mask[13:38].mean())
        ray = (z-camera)/np.linalg.norm(z-camera)
        lat = np.cross(R[:, 2], ray)
        lat /= max(np.linalg.norm(lat), 1e-6)
        sigma_depth = min(depth*.5, depth*lost_h/height) + 1.8*centre_cover
        sigma_lat = .5*lost_w*depth/grid.K[0,0]
        noise = sigma_depth**2*np.outer(ray,ray) + sigma_lat**2*np.outer(lat,lat)
        event['method'] = 'uncertainty'
        restored = None
        if use_wheel:
            restored = self._from_wheel(history, pts, prior, R, p, event)
        if self.mode in ('bearing', 'guard', 'grid', 'grid_no_wheel'):
            # Contact depth is sensitive to the bottom row. Use the wheel
            # for the bearing only. A horizontal truncation alone is not
            # evidence that the depth or vertical centre changed.
            mid = (r+l)/2
            event['method'] = 'hold'
            extra = np.zeros_like(cov)
            if self.mode != 'bearing' and bottom-b > 2. and lost_h > 2.:
                extra = sigma_depth**2*np.outer(ray,ray)
                event['method'] = 'uncertainty'
            edge = visible_edge(m.box, (u,width), blockers)
            if lost_w > 2. and restored is not None:
                centre = prior.copy()
                centre[:2] = restored[0]
                col = grid.project([(centre-p) @ R])[0,0]
                # The visible midpoint can shift by at most half of the
                # missing width. Reject corrections opposing an exposed end.
                if np.isfinite(col) and (edge is None or (col-mid)*(edge-mid) > 0):
                    edge = mid + np.clip(col-mid, -.5*lost_w, .5*lost_w)
                    event['method'] = 'wheel'
            if event['method'] != 'wheel':
                event['anchors'] = []
            if lost_w > 2. and edge is not None:
                if event['method'] != 'wheel':
                    event['method'] = 'edge'
                z = self._shift(z, camera, rotation, mid, edge, t+.42*(b-t))
            elif self.mode != 'bearing' and lost_w > 2.:
                extra += sigma_lat**2*np.outer(lat,lat)
                event['method'] = 'uncertainty'
            return z, cov + extra
        if restored is not None:
            centre, sigma = restored
            # The same clean history informs both the anchor and the prior.
            # Replace the corrupted observation, never fuse it a second time.
            corrected = z.copy()
            corrected[:2] = centre
            event['method'] = 'wheel'
            return corrected, cov + sigma**2*np.outer(ray, ray)
        if self.mode in ('edge', 'wheel'):
            edge = visible_edge(m.box, (u, width), blockers)
            if edge is not None:
                z = self._shift(z, camera, rotation, (l+r)/2, edge, t+.42*(b-t))
                event['method'] = 'edge'
        return z, cov + noise

    def _shift(self, z, camera, rotation, mid, edge, row):
        pix = np.array([[mid, row], [edge, row]], dtype=float)
        rays = cv2.undistortPoints(pix[:,None], self.grid.K, self.grid.D)[:,0]
        return z + rotation[:2].T @ ((rotation[2] @ (z-camera))*(rays[1]-rays[0]))

    def _from_wheel(self, history, pts, prior, R, p, event):
        refs = [s.offsets for s in history if s.offsets is not None]
        if len(refs) < 2 or not pts:
            return None
        offsets = np.median(refs, axis=0)
        choices = []
        for pt in pts:
            u,v,score = pt
            xyz = self.grid.ground([[u,v], [u,v-2], [u,v+2]]) @ R.T + p
            sigma = .5*np.linalg.norm(xyz[1]-xyz[2])
            if not np.isfinite(sigma) or sigma > 1.8:
                continue
            for i, offset in enumerate(offsets):
                centre = xyz[0,:2] + offset
                dist = np.linalg.norm(centre-prior[:2])
                if dist < min(1.2, .5*np.linalg.norm(offsets[0]-offsets[1])):
                    choices.append((dist/score, i, pt, centre, sigma))
        if not choices:
            return None
        # Keep at most one observation per wheel, matched to its last ground offset.
        best = {}
        for item in sorted(choices, key=lambda x: x[0]):
            best.setdefault(item[1],item)
        event['anchors'] = [c[2] for c in best.values()]
        return np.mean([c[3] for c in best.values()],axis=0), max(c[4] for c in best.values())

