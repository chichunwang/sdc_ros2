"""Ego / camera / world geometry and the official evaluation scope (ROI + camera FOV).

Frames
- ego:    x forward, y left, z up (metres)  -- the submission frame
- camera: OpenCV, x right, y down, z forward
- world:  fixed frame of the provided ego poses; T_world_ego maps ego points to world
"""
import numpy as np

# Rotation that maps ego axes to OpenCV camera axes for a forward-looking camera
# (cam_x = -ego_y, cam_y = -ego_z, cam_z = ego_x).
R_CAM_EGO_FORWARD = np.array([[0.0, -1.0, 0.0],
                              [0.0, 0.0, -1.0],
                              [1.0, 0.0, 0.0]])

IMAGE_WIDTH = 1440
IMAGE_HEIGHT = 928
MIN_DEPTH = 0.2
ROI = dict(x=(0.0, 80.0), y=(-35.0, 35.0), z=(-6.0, 8.0))


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def transform(T, pts):
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    return pts @ T[:3, :3].T + T[:3, 3]


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def distort(xn, D):
    """Apply the plumb_bob (OpenCV k1,k2,p1,p2,k3) model to normalised image coordinates (n,2)."""
    if D is None:
        return xn
    k1, k2, p1, p2, k3 = (list(D) + [0.0] * 5)[:5]
    x, y = xn[:, 0], xn[:, 1]
    r = x * x + y * y
    v = 1 + k1 * r + k2 * r * r + k3 * r * r * r
    return np.stack([x * v + 2 * p1 * x * y + p2 * (r + 2 * x * x),
                     y * v + p1 * (r + 2 * y * y) + 2 * p2 * x * y], axis=1)


def project(K, T_cam_ego, pts_ego, D=None):
    """Project ego-frame points (with optional plumb_bob distortion D). Returns (uv (n,2), depth (n,))."""
    K = np.asarray(K, dtype=float)
    pc = transform(np.asarray(T_cam_ego, dtype=float), pts_ego)
    z = pc[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = distort(pc[:, :2] / z[:, None], D) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def in_roi(pts_ego):
    p = np.asarray(pts_ego, dtype=float).reshape(-1, 3)
    m = np.ones(len(p), dtype=bool)
    for k, axis in enumerate('xyz'):
        lo, hi = ROI[axis]
        m &= (p[:, k] >= lo) & (p[:, k] <= hi)
    return m


def in_fov(K, T_cam_ego, pts_ego, width=IMAGE_WIDTH, height=IMAGE_HEIGHT, min_depth=MIN_DEPTH, D=None):
    uv, z = project(K, T_cam_ego, pts_ego, D)
    ok = z > min_depth
    ok &= np.isfinite(uv).all(axis=1)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return ok


def in_scope(K, T_cam_ego, pts_ego, **kw):
    """Official evaluation scope: inside the BEV ROI and the projected centre inside the image."""
    pts = np.asarray(pts_ego, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    return in_roi(pts) & in_fov(K, T_cam_ego, pts, **kw)


def scope_from_calibration(calib):
    """Scope mask function matching the official metric: ROI (inclusive) and the distorted projection of
    the centre inside [0, width) x [0, height) with camera depth > 0.2 m."""
    K, T, D = calib['K'], calib['T_camera_from_ego'], calib.get('D')
    w, h = calib['width'], calib['height']
    return lambda pts: in_scope(K, T, pts, width=w, height=h, D=D)
