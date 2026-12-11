"""Causal ego-pose time alignment.

Observation (M02): the released pose of frame k is the NDT pose stamped t_pose(k) (zero-order hold,
~92 ms old), while the image was taken at camera_timestamp t_cam(k); t_cam - t_pose jitters between
~14 and ~170 ms. At 12 m/s that is 0.2-2 m of ego travel that changes from frame to frame, which
makes parked vehicles look like they move in the world frame.

Model: between pose messages the ego moves with a constant body twist. From the last two distinct
released poses (past only) we get the twist xi = log(T_{k-1}^-1 T_k) / (t_k - t_{k-1}) and evaluate
T(t) = T_k exp(xi (t - t_k)) for t >= t_k (extrapolation, never uses future poses).
"""
import numpy as np
from scipy.spatial.transform import Rotation


class PoseExtrapolator:
    def __init__(self, max_extrap_s=0.3):
        self.prev = None          # (t, T) of the previous distinct pose
        self.cur = None           # (t, T) of the latest pose
        self.xi = None            # (omega, v) body twist, rad/s and m/s
        self.max_extrap_s = max_extrap_s

    def push(self, t_pose_s, T):
        """Add the released pose of the current frame (call once per frame, in order)."""
        if self.cur is not None and abs(t_pose_s - self.cur[0]) < 1e-6:
            return                                    # pose not updated (zero-order hold)
        if self.cur is not None:
            self.prev = self.cur
        self.cur = (t_pose_s, np.asarray(T, float))
        if self.prev is not None:
            dt = self.cur[0] - self.prev[0]
            if dt > 1e-3:
                D = np.linalg.inv(self.prev[1]) @ self.cur[1]
                w = Rotation.from_matrix(D[:3, :3]).as_rotvec() / dt
                self.xi = (w, D[:3, 3] / dt)

    def at(self, t_s):
        """Pose at time t (extrapolated from the latest pose with the last twist)."""
        t0, T0 = self.cur
        if self.xi is None:
            return T0
        tau = float(np.clip(t_s - t0, -self.max_extrap_s, self.max_extrap_s))
        w, v = self.xi
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(w * tau).as_matrix()
        D[:3, 3] = v * tau          # first-order translation (rotation per step is tiny)
        return T0 @ D
