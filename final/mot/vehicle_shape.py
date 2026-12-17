"""Online, per-car size evidence and conservative optical-depth updates.

All observations are in the current static ego frame. Each reporting track
owns its posterior. Only the previous posterior can authorize a correction.
"""
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .body_fit import project, wrap


# Coarse metric hypotheses, not labels. Width is weakly observed in a side view.
NAMES = ('compact', 'sedan', 'suv', 'van')
BASE = np.array([[3.93, 1.72, 1.49], [4.65, 1.82, 1.47],
                 [4.62, 1.89, 1.73], [5.00, 1.97, 1.94]])
STEPS = np.array(list(product((-.24, 0., .24), (-.08, 0., .08), (-.09, 0., .09))))
BANK = (BASE[:, None] + STEPS).reshape(-1, 3)
LOG_PRIOR = np.repeat(np.log([.25, .35, .3, .1]), len(STEPS))
LOG_PRIOR -= np.tile(.5 * np.count_nonzero(STEPS, axis=1), len(BASE))


@dataclass
class VehicleShape:
    """Bound repeated evidence from correlated views. Retain size through short gaps."""
    samples: list = field(default_factory=list)
    stamp: float = -np.inf

    def begin(self, time):
        if time <= self.stamp:
            return False
        if time - self.stamp > 3.:
            self.samples.clear()
        self.stamp = time
        return True

    def estimate(self):
        logits = LOG_PRIOR.copy()
        weight = sum(w for _, w, _ in self.samples)
        if weight:
            # Repeated observations of one side share calibration and template errors.
            logits -= min(1., 5. / weight) * sum(w * loss for _, w, loss in self.samples)
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        mean = prob @ BANK
        sigma = np.sqrt(prob @ ((BANK - mean)**2) + np.square([.09, .065, .05]))
        mass = prob.reshape(len(BASE), -1).sum(axis=1)
        n = len(self.samples)
        ready = (n >= 3 and weight >= 1.5 and self.stamp - self.samples[-1][0] <= 2.
                 and self.samples[-1][0] - self.samples[0][0] >= .12
                 and sigma[0] < .34 and sigma[2] < .15)
        return mean, sigma, mass, bool(ready)

    def observe(self, loss, weight):
        if self.samples and self.stamp - self.samples[-1][0] < .055:
            return False
        self.samples.append((self.stamp, weight, np.minimum(loss - loss.min(), 5.)))
        del self.samples[:-16]
        return True


def _visibility(frame, box):
    """Cityscapes car/truck/bus support inside the body, including narrow occluders."""
    if frame.labels is None:
        return 0.
    l, t, r, b = box
    x = np.linspace(l + .15*(r-l), r - .15*(r-l), 15)
    y = np.linspace(t + .28*(b-t), b - .25*(b-t), 7)
    h, w = frame.labels.shape
    patch = frame.labels[np.ix_((y*h/frame.grid.height).astype(int).clip(0, h-1),
                                (x*w/frame.grid.width).astype(int).clip(0, w-1))]
    vehicle = (patch >= 13) & (patch <= 15)
    return float(min(vehicle.mean(), (vehicle.mean(axis=0) >= .5).mean()))


def _axes(grid, yaw, centre):
    side = np.cross(grid.up, [np.cos(yaw), np.sin(yaw), 0.])
    side /= np.linalg.norm(side)
    if side @ (centre - grid.camera) > 0:
        side = -side
    return side


def _silhouettes(grid, midpoint, side, yaw, sizes):
    """Translate near-side wheel midpoint to the footprint, then project each size."""
    centres = midpoint - .45 * sizes[:, 1:2] * side
    poses = np.column_stack((centres[:, :2], np.full(len(sizes), yaw), sizes))
    uv = project(grid, poses)[:, :16]
    low, high = uv.min(axis=1), uv.max(axis=1)
    return high - low, .5*(high + low), centres + sizes[:, 2:3]*grid.up/2


def _anchor(grid, pts, yaw):
    """Return the contacts, depth sensitivity to a row error and axial alignment."""
    uv = np.array([p[:2] for p in pts], float)
    q = grid.ground(np.vstack((uv, uv + [0., 1.5], uv - [0., 1.5])))
    if not np.isfinite(q).all():
        return None
    mid = q[:2].mean(axis=0)
    span = q[1] - q[0]
    wheelbase = np.linalg.norm(span)
    sensitivity = abs((q[2:4] - q[4:]) @ grid.R[2]).max() / 2.
    side = _axes(grid, yaw, mid)
    side_view = abs(side @ (mid-grid.camera)) / max(np.linalg.norm(mid-grid.camera), 1.)
    alignment = abs(span @ side) / max(wheelbase, .01)
    if not 1.85 < wheelbase < 3.65 or side_view < .58 or alignment > .54 or sensitivity > 1.5:
        return None
    return mid, side, wheelbase, sensitivity, alignment


def _size_depth(grid, ray, dims, yaw, observed):
    """Solve for width- and height-based optical depths without the wheel pixels."""
    d = np.full(2, grid.R[2] @ ray)
    for _ in range(3):
        centre = grid.camera + d[:, None]*ray/(grid.R[2] @ ray)
        ground_xy = centre[:, :2] - grid.up[:2]*dims[2]/2
        pose = np.column_stack((ground_xy, np.full(2, yaw), np.tile(dims, (2, 1))))
        extent = np.ptp(project(grid, pose)[:, :16], axis=1)
        d *= np.clip(extent.diagonal()/observed, .65, 1.45)
    return d


def _network_sizes(frame, di, yaw, wh, ray, prior, ready):
    """Fit size at network depth, without using contact-row depth or axle span."""
    m = frame.meas[di]
    depth = m.cues.get('net', np.nan)
    grid = frame.grid
    if not np.isfinite(depth) or depth < 4. or m.score < .65:
        return None
    centre = grid.camera + ray*depth/(grid.R[2] @ ray)
    sizes = np.vstack((prior, BANK))
    xy = centre[:2] - sizes[:, 2:3]*grid.up[:2]/2
    uv = project(grid, np.column_stack((xy, np.full(len(sizes), yaw), sizes)))[:, :16]
    residual = np.log(np.maximum(np.ptp(uv, axis=1), 1.) / wh)
    # Box and network scale errors are correlated between the two axes.
    scale = residual.mean(axis=1)
    ratio = residual[:, 0] - residual[:, 1]
    loss = .5*((scale/.085)**2 + (ratio/.10)**2)
    if not np.isfinite(loss).all() or loss[1:].min() > 4.5 or (ready and loss[0] > 6.):
        return None
    return loss[1:]


def refine_vehicle(frame, di, state, z, T_we, mode):
    """Return a new report-only observation, or the original 21d observation."""
    event = frame.events.get(di)
    if event is None or 'body' not in event or not state.begin(frame.time):
        return z
    grid = frame.grid
    body = event['body']
    dims, sigma, mass, ready = state.estimate()
    result = event['size'] = dict(dims=dims, sigma=sigma, mass=mass, ready=ready,
                                  n=len(state.samples), learned=False, dz=0., du=0.,
                                  reason='occluded', confidence=0.)
    if event['blocked'] or event['method'] != 'clear':
        return z
    l, t, r, b = event['box']
    w, h = r-l, b-t
    extent, roof, glass, lights, _ = body['cues']
    visible = _visibility(frame, event['box'])
    yaw = body['pose'][2]
    # The paint cue is optional and never overrides a turn.
    motion = np.exp(-.5 * (wrap(yaw-body['yaw']) / .32)**2)
    paint = None if body['lane'] is None else float(np.exp(-.5*(wrap(yaw-body['lane'])/.26)**2))
    view = np.clip(np.array([roof/.40, glass/.55, lights/.80]), 0., 1.) * visible
    result.update(visible=visible, motion=motion, paint=paint, roof=view[0], glass=view[1],
                  lamp=view[2], wheel=0., reason='visibility')
    if visible < .83 or extent > 4. or motion < .32 or max(view[:2]) < .28:
        return z
    guarded = mode == 'guarded'
    if guarded:
        # The silhouette has to be reliable, even if the wheels are invisible.
        # Do not train with the fused position, which already includes ground depth.
        ray = np.asarray(body['before']) - grid.camera
        if grid.R[2] @ ray < 3.:
            return z
        loss_net = _network_sizes(frame, di, body['yaw'], [w, h], ray, dims, ready)
        if loss_net is not None:
            weight = visible * np.sqrt(motion) * (.5 + .5*max(view[:2]))
            result['learned'] = state.observe(loss_net, weight)
            result['size_net'] = frame.meas[di].cues['net']
    pts = event['anchors']
    result['reason'] = 'wheel_pair'
    if len(pts) != 2:
        return z
    if any(not l <= u <= r or abs(v-b) > .14*h for u, v, _ in pts):
        result['reason'] = 'wheel_geometry'
        return z
    support = _anchor(grid, pts, yaw)
    if support is None:
        result['reason'] = 'wheel_geometry'
        return z
    mid, side, wheelbase, sensitivity, alignment = support
    wheel = np.clip(min(p[2] for p in pts) / .75, 0., 1.) * np.exp(-.5*(alignment/.36)**2)
    appearance = .52*view[0] + .36*view[1] + .12*view[2]
    trust = wheel * np.sqrt(motion) * (.45 + .55*appearance)
    if paint is not None:
        trust *= .9 + .1*paint
    result.update(wheel=wheel, confidence=trust, wheelbase=wheelbase, sensitivity=sensitivity,
                  reason='weak_landmarks')
    if trust < .3:
        return z
    wh, centres_uv, centres = _silhouettes(grid, mid, side, yaw, np.vstack((dims, BANK)))
    observed = np.array([w, h])
    shift = .5*np.array([l+r, t+b]) - centres_uv
    depth = grid.R[2] @ (centres[0]-grid.camera)
    if depth <= 3.:
        return z
    # Relative scale, axle spacing and centring reject wheels of adjacent cars.
    noise = np.hypot([.075, .085], sensitivity / depth)
    err = np.log(np.maximum(wh, 1.) / observed) / noise
    axle = (wheelbase - .62*np.r_[dims[0], BANK[:, 0]]) / (.24 + sensitivity*.2)
    offset = shift[:, 0] / max(4., .065*w)
    loss = .5*(np.sum(err**2, axis=1) + .65*axle**2 + offset**2)
    result.update(reason='template_mismatch', residual=loss[0])
    if loss[1:].min() > 5. or (ready and loss[0] > 7.):
        return z
    result.update(reason='learning', wheel_depth=depth)
    if not ready:
        if not guarded:
            result['learned'] = state.observe(loss[1:], trust)
        return z
    R, p = T_we[:3, :3], T_we[:3, 3]
    ego = (z-p) @ R
    ray = ego-grid.camera
    current = grid.R[2] @ ray
    if current < 3.:
        return z
    # Estimate depth independently from the stored size and this silhouette.
    # Normalise at the observed ray rather than reusing the contact-derived position.
    depth_wh = _size_depth(grid, ray, dims, yaw, observed)
    err_wh = depth * np.hypot(sigma[[0, 2]]/dims[[0, 2]], [.055, .065])
    err_wheel = np.hypot(sensitivity, .18)
    discrepancy = (depth_wh-depth) / np.hypot(err_wh, err_wheel)
    result.update(reason='disagreement', depth_wh=depth_wh, input_depth=current,
                  err_wh=err_wh, err_wheel=err_wheel)
    if not np.isfinite(discrepancy).all() or max(abs(discrepancy)) > 1.8 or abs(offset[0]) > 1.6:
        return z
    precision = 1. / np.square(np.r_[err_wheel, err_wh])
    target = np.average(np.r_[depth, depth_wh], weights=precision)
    agreement = np.exp(-.5*np.mean(discrepancy**2))
    quality = trust * agreement
    result.update(target=target, confidence=quality, reason='uncertain')
    if quality < .3 or abs(target-current) > max(1.5, .12*current):
        return z
    # Reject contradictory observations from the size history as well as the report.
    if not guarded:
        result['learned'] = state.observe(loss[1:], quality)
    # Clamp the influence of correlated image information. A lateral-only mode
    # isolates how much of the result is explained by the new scale prior.
    du = np.clip(quality*shift[0, 0], -3., 3.)
    dz = 0.
    result['reason'] = 'bearing'
    if mode == 'range':
        gain = min(.55, quality / (1. + (err_wheel/.9)**2))
        dz = np.clip(gain*(target-current), -.55, .55)
        result['reason'] = 'range'
    if guarded:
        # Reject conflicts rather than pulling toward the highest-precision cue.
        # Use only the common part of the wheel and silhouette innovations.
        shape_depth = np.average(depth_wh, weights=precision[1:])
        result.update(shape_depth=shape_depth, reason='conflict')
        if (shape_depth-current)*(depth-current) <= 0 or max(abs(discrepancy)) > 1.:
            return z
        common = np.sign(depth-current)*min(abs(depth-current), abs(shape_depth-current))
        gain = quality / (1. + (err_wheel/.75)**2)
        dz = np.clip(gain*common, -.35, .35)
        du = 0.
        result['reason'] = 'range'
    result.update(dz=dz, du=du)
    delta = ray*(dz/current) + grid.R[0]*(du*current/grid.K[0, 0])
    return z + R @ delta

