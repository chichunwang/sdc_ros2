"""Current-frame kerb lines from the semantic map (moving ego, Track02).

The inner edge of the sidewalk (Cityscapes train id 1) is the kerb. Sidewalk pixels below the horizon are
projected onto the nominal ego road plane; in every 1 m bin of forward distance the innermost sidewalk point
on each side (y > 1.5 m left, y < -1.5 m right) is kept, and a straight line y = a + b x is fitted with a
Huber-weighted least squares. The road surface itself is not used: queued cars hide it, so its visible
extent is not the road edge. Only the given frame is used (no sequence state)."""
import numpy as np

from .road_grid import RoadGrid

SIDEWALK = 1


class KerbLines:
    def __init__(self, calib, labels, height, *, xmin=4.0, xmax=35.0, min_bins=5, stride=2):
        self.left = self.right = None
        if labels is None:
            return
        R = calib.T_cam_ego[:3, :3]
        grid = RoadGrid(calib, R[:, 2], height)
        H, W = labels.shape
        sc = W / float(calib.width)
        lab = labels[::stride, ::stride]
        vv, uu = np.nonzero(lab == SIDEWALK)
        if len(uu) < 50:
            return
        pix = np.column_stack(((uu * stride + .5) / sc, (vv * stride + .5) / sc))
        p = grid.ground(pix)
        ok = np.isfinite(p[:, 0]) & (p[:, 0] >= xmin) & (p[:, 0] <= xmax)
        p = p[ok]
        self.left = self._fit(p, +1, min_bins)
        self.right = self._fit(p, -1, min_bins)

    @staticmethod
    def _fit(p, side, min_bins):
        q = p[side * p[:, 1] > 1.5]
        if len(q) < 20:
            return None
        xs, ys = [], []
        for b in np.unique(np.floor(q[:, 0])):
            y = q[np.floor(q[:, 0]) == b, 1]
            if len(y) >= 3:
                xs.append(b + .5)
                ys.append(np.min(side * y) * side)        # innermost sidewalk point of this bin
        if len(xs) < min_bins:
            return None
        x, y = np.array(xs), np.array(ys)
        w = np.ones_like(x)
        for _ in range(5):
            A = np.column_stack((np.ones_like(x), x)) * w[:, None]
            a, b = np.linalg.lstsq(A, y * w, rcond=None)[0]
            r = y - (a + b * x)
            s = max(1.4826 * np.median(np.abs(r)), .2)
            w = np.sqrt(np.minimum(1., 1.5 * s / np.maximum(np.abs(r), 1e-9)))
        inl = np.abs(r) <= 3 * s
        if inl.sum() < min_bins:
            return None
        return float(a), float(b), float(s), float(x[inl].min()), float(x[inl].max())

    def inside(self, x, y):
        """Signed distance (m) of ego point (x, y) inside the kerb on its own side; None when no line covers x."""
        line = self.left if y > 0 else self.right
        if line is None:
            return None
        a, b, s, x0, x1 = line
        if not (x0 - 10. <= x <= x1 + 10.):
            return None
        yk = a + b * x
        return float(yk - y) if y > 0 else float(y - yk)
