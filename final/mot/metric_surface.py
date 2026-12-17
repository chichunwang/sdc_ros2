"""Causal road profile for reporting only. Distances are optical depths in metres."""
import cv2
import numpy as np

from .road_grid import RoadGrid

# Median camera clearance from road flow and pose translation on M02 (Dev).
CLEARANCE = 1.668
MODES = ('height', 'profile', 'local', 'verified', 'uncertainty')
FORWARD = np.array([4., 7., 11., 16., 23., 32., 44., 58.])
BEARING = np.linspace(-.8, .8, 7)


class MetricSurface(RoadGrid):
    """Interpolate road relief along the plane normal in forward/azimuth cells."""

    def __init__(self, calib, normal, mode):
        if mode not in MODES:
            raise ValueError('Unknown metric surface mode')
        R, t = calib.T_cam_ego[:3, :3], calib.T_cam_ego[:3, 3]
        super().__init__(calib, R[:, 2] if normal is None else normal, CLEARANCE + (R.T @ t)[2])
        self.mode = mode
        self.cells = np.zeros((len(FORWARD), len(BEARING)))
        self.support = np.zeros_like(self.cells)
        self.ready = mode == 'height'

    def observe(self, labels, depth, previous=None):
        """Scale current road depth at 5-9 m. Only pool views of a fixed camera."""
        if self.mode == 'height' or labels is None or depth is None:
            return
        h, w = depth.shape
        if labels.shape != depth.shape:
            labels = cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = cv2.erode((labels == 0).astype('uint8'), np.ones((7, 7), 'uint8'))
        j, i = np.nonzero(mask[h//3:int(.95*h):6, ::6])
        j, i = h//3 + 6*j, 6*i
        if len(i) < 80:
            return
        uv = np.column_stack(((i+.5)*self.width/w-.5, (j+.5)*self.height/h-.5))
        points = super().ground(uv) - self.camera
        z = points @ self.R[2]
        x, y = points[:, :2].T
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = depth[j, i] / z
        ok = (x > 3) & (x < 58) & (ratio > .5) & (ratio < 2.)
        near = ok & (x >= 5) & (x <= 9) & (abs(y) < 3)
        if near.sum() < 20:
            return
        scale = np.median(ratio[near])
        if np.median(abs(ratio[near]/scale-1)) > .045:
            return
        # Reconstruct offsets from the reference plane. Use actual forward
        # positions for binning, rather than those on the nominal plane.
        ok &= abs(ratio / scale - 1) < .20
        offset = self.distance * (1 - ratio[ok]/scale)
        angle = y[ok]/x[ok]
        forward = x[ok]*ratio[ok]/scale
        for k, center in enumerate(FORWARD[1:-1], 1):
            band = abs(forward-center) <= max(2.5, .26*center)
            for l, bearing in enumerate(BEARING[1:-1], 1):
                sample = offset[band & (abs(angle-bearing) <= .22)]
                if len(sample) < 6:
                    continue
                med = np.median(sample)
                mad = np.median(abs(sample-med))
                weight = min(1., len(sample)/24) / (1 + (mad/.06)**2)
                self.support[k, l] = weight
                self.cells[k, l] = np.clip(med, -.18, .18)*weight
        self.ready = bool(self.support.any())
        if self.ready and previous is not None and previous.ready and np.allclose(self.up, previous.up):
            self.cells = .85*previous.cells + .15*self.cells
            self.support = .85*previous.support + .15*self.support

    def relief(self, xy):
        """Bilinear interpolation, tapering to zero at unsupported edges."""
        x, y = (np.asarray(xy).reshape(-1, 2) - self.camera[:2]).T
        u = np.interp(x, FORWARD, np.arange(len(FORWARD)))
        v = np.interp(y/np.maximum(x, .1), BEARING, np.arange(len(BEARING)))
        i = np.minimum(u.astype(int), len(FORWARD)-2)
        j = np.minimum(v.astype(int), len(BEARING)-2)
        a, b = u-i, v-j
        m = self.cells
        return ((1-a)*((1-b)*m[i, j] + b*m[i, j+1])
                + a*((1-b)*m[i+1, j] + b*m[i+1, j+1]))

    def surface(self, xy):
        point = super().surface(xy)
        point[:, 2] += self.relief(xy)/self.up[2]
        return point

    def ground(self, pixels):
        point = super().ground(pixels)
        valid = np.isfinite(point).all(axis=1)
        flat = point[valid] - self.camera
        guess = point[valid]
        for _ in range(10):
            new = self.camera + flat*(1 - self.relief(guess[:, :2])/self.distance)[:, None]
            if np.all(abs(new-guess) < 1e-5):
                break
            guess = new
        # Reject unstable intersections near a horizon or a steep discontinuity.
        residual = (new-self.camera) @ self.up + self.distance - self.relief(new[:, :2])
        new[abs(residual) > .001] = np.nan
        point[valid] = new
        return point

    def delta(self, box, ground_height, border, cues=None):
        """Change in contact depth. Keep class-specific centre offsets intact."""
        l, _, r, bottom = box
        if not self.ready or bottom >= self.height-border or l <= border or r >= self.width-border:
            return 0.
        uv = [[(l+r)/2, bottom]]
        flat = super().ground(uv)[0] - self.camera
        if not 4 < flat[0] < 55:
            return 0.
        z = flat @ self.R[2]
        shift = 0. if self.mode == 'local' else z*(1 - (ground_height+self.camera[2])/self.distance)
        if self.mode != 'height':
            relief = (self.ground(uv)[0] - self.camera) @ self.R[2] - z
            if self.mode in ('verified', 'uncertainty'):
                # Do not let a network-derived slope override a contradicting
                # silhouette, or push the estimate past either supporting cue.
                d = cues['ground'] + shift
                margins = [np.sign(relief)*(cues.get(k, np.nan)-d) for k in ('height', 'net')]
                if not np.isfinite(margins).all() or min(margins) <= 0.:
                    return shift
                relief = np.sign(relief)*min(abs(relief), min(margins))
            shift += relief
        return float(shift) if np.isfinite(shift) else 0.

    def variance(self, z):
        """Relative range variance from uncertain clearance, pitch and contact row."""
        # Half the Dev height IQR, a 0.1 degree attitude error and a 2 px
        # contact error. These are sensitivity assumptions, not fitted residuals.
        angular = np.deg2rad(.1)**2 + (2./self.K[1, 1])**2
        return (.05**2 + z*z*angular) / self.distance**2

