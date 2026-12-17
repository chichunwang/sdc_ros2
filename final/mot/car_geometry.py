"""Static-camera car centre measurements for the reporting filter only."""
import cv2
import numpy as np


def _pixels(pc, K, D):
    return cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0][:, 0]


def car_center(z, box, history, velocity, cov_v, T_cw, K, D, net_weight, cfg):
    """Use the previous motion posterior and the current silhouette, never future frames.

    z already includes the nominal support correction from _heading_shift.
    A full rectangle and a one-sided crop constrain different quantities.
    """
    mode = cfg.car_geometry
    left, top, right, bottom = box
    width, height = round(2 * K[0, 2]), round(2 * K[1, 2])
    cut_l, cut_r = left <= 3, right >= width - 3
    if min(top, height - bottom) <= 3 or (cut_l and cut_r) or right <= left:
        return z
    R, t = T_cw[:3, :3], T_cw[:3, 3]
    ray = z + R.T @ t
    distance = np.linalg.norm(ray[:2])
    # Nominal silhouette half-length from the static capture geometry.
    a, b = 2.1, cfg.half_width['Car']
    if distance <= np.hypot(a, b) or (R @ ray)[2] <= np.hypot(a, b):
        return z
    direction = ray[:2] / distance
    if cut_l or cut_r:
        if mode not in ('entry', 'all', 'enter_only', 'borders', 'border_depth') or len(history) < 2:
            return z
        # Demand two consecutive increases of the inner edge's distance
        # from the same border. Ignore narrowing exits and re-occlusions.
        widths = [s[6] - s[5] for s in history[-2:]] + [right - left]
        if any((s[5] > 3 if cut_l else s[6] < width - 3) or s[7] >= .5 for s in history[-2:]):
            return z
        if min(np.diff(widths)) <= 0 or widths[2] - widths[0] < cfg.img_fast_px:
            return z
        # A cropped midpoint moves at about half the edge speed. Marginalise
        # over unknown yaw: E|cos| = E|sin| = 2/pi. Shrink the correction
        # by the visible fraction, since a sliver gives very little evidence.
        span = 2 * (a + b) / np.pi * np.array([-direction[1], direction[0]])
        offsets = np.stack([-span, span])
    else:
        if mode in ('entry', 'enter_only', 'borders', 'border_depth'):
            return z
        speed = np.linalg.norm(velocity)
        if speed < cfg.heading_min_speed or np.sqrt(np.trace(cov_v)) > .5 * speed:
            return z
        h = velocity / speed
        normal = np.array([-h[1], h[0]])
        if mode in ('face', 'all'):
            # Only the central depth sample sees a face rather than the
            # nearest corner. Linearise the log fusion using its final share.
            c, s = abs(h @ direction), abs(normal @ direction)
            end = cfg.off_end['Car']
            support = end * c + b * s
            face = min(end / max(c, 1e-9), b / max(s, 1e-9))
            z = z + net_weight * (face - support) * ray / np.linalg.norm(ray)
        if mode == 'face':
            return z
        offsets = np.array([a*h + b*normal, a*h - b*normal, -a*h + b*normal, -a*h - b*normal])

    pc = R @ z + t
    corners = pc + offsets @ R[:, :2].T
    if corners[:, 2].min() <= .2:
        return z
    uv = _pixels(pc[None], K, D)[0]
    columns = _pixels(corners, K, D)[:, 0]
    if cut_l or cut_r:
        expected = np.ptp(columns)
        if expected <= right - left:
            return z
        fraction = (right - left) / expected
        du = (-1 if cut_l else 1) * .5 * fraction * (expected - (right - left))
    else:
        # Under perspective the middle of the extrema is not the projected
        # centre. Apply the inverse bias at constant optical depth.
        du = uv[0] - .5 * (columns.min() + columns.max())
    pixels = np.array([uv, uv + [du, 0.]])
    rays = cv2.undistortPoints(pixels[:, None], K, D)[:, 0]
    return z + R[:2].T @ (pc[2] * (rays[1] - rays[0]))


def exit_covariance(ray, box, history, age, width, height, cfg):
    """Extra observation noise for a short, outward-moving, one-sided crop.

    The height cue disappears and the depth sample can slide across a car
    face. Model this shared bias as a uniform offset over the car length.
    A clipped midpoint can also miss half the invisible silhouette width.
    Keep both observations, but discount successive correlated crop errors.
    """
    left, top, right, bottom = box
    if (left <= 3) == (right >= width - 3) or min(top, height-bottom) <= 3:
        return None
    side = -1 if left <= 3 else 1
    refs = [s for s in history if min(s[5], width-s[6]) > 3 and s[7] < .5]
    if len(refs) < 3 or age - refs[-3][8] > cfg.img_move_n:
        return None
    if side * (refs[-1][1] - refs[-3][1]) < cfg.img_fast_px:
        return None
    full = np.median([s[6]-s[5] for s in refs[-3:]])
    missing = max(0., 1. - (right-left)/full)
    # Use nominal half-length as the largest midpoint error. The second
    # moment of a uniform [0, a] bias about zero is a^2/3.
    variance = cfg.off_end['Car']**2 / 3.
    radial = ray / max(np.linalg.norm(ray), 1e-6)
    lateral = np.array([-radial[1], radial[0], 0.])
    lateral /= max(np.linalg.norm(lateral), 1e-6)
    repeats = 1 + sum(s[8] > refs[-1][8] for s in history)
    return repeats * variance * (np.outer(radial, radial) + missing**2 * np.outer(lateral, lateral))


def exit_depth(report, s, ts, T_cw, width, cfg, *, fresh):
    """Blend optical depth with a short prediction from the last complete view.

    Keep the instantaneous bearing, including on duplicate frames. Never update
    the posterior from this estimate: the two estimates share past observations.
    """
    z = report.x[:3]
    if min(s[5], width-s[6]) > 3:
        # Repeated images cannot refresh the anchor.
        if fresh:
            report.full_view = None
            speed = np.linalg.norm(report.x[3:5])
            if (s[7] < .5 and speed >= cfg.heading_min_speed
                    and np.sqrt(np.trace(report.P[3:5, 3:5])) <= .5*speed):
                report.full_view = (ts, report.x.copy(), report.P.copy())
        return z
    if report.full_view is None or s[7] >= .5 or (s[5] <= 3 and s[6] >= width-3):
        return z
    t0, state, cov = report.full_view
    dt = (ts-t0)*1e-9
    if not 0 < dt <= 1.:
        return z
    R, t = T_cw[:3, :3], T_cw[:3, 3]
    pc = R @ z + t
    prior = R @ state[:3] + t
    v = R[:, :2] @ state[3:5]
    side = -1 if s[5] <= 3 else 1
    if min(pc[2], prior[2]) <= .2 or side*(v[0]*prior[2]-prior[0]*v[2]) <= 0:
        return z
    predicted = prior[2] + dt*v[2]
    if predicted <= .2:
        return z
    jac = np.r_[R[2], dt*R[2, :2]]
    pred_var = jac @ cov @ jac + (.5*cfg.q_acc['Car']*dt**2)**2
    crop_var = cfg.off_end['Car']**2 / 3.
    # Cauchy taper for unexpected turns or a bad motion estimate.
    diff = predicted - pc[2]
    gain = crop_var / (crop_var + pred_var + (diff/cfg.off_end['Car'])**2 * crop_var)
    return z + R.T @ pc * (gain*diff/pc[2])
