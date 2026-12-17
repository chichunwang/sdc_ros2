"""Causal, sequence-local upper-body support for occluded scooters."""
import json
from dataclasses import dataclass, field

import cv2
import numpy as np

from .dataset import ROOT
from .geometry import transform
from .road_grid import RoadGrid


def load_poses(seq):
    return [json.loads((ROOT / 'outputs/cache' / tag / (seq + '.json')).read_text())['frames']
            for tag in ('rider_pose', 'rider_zoom')]


@dataclass
class Anchor:
    points: np.ndarray     # helmet/head, shoulder centre, trunk centre
    colour: np.ndarray | None  # local BGR medians, no face embedding
    scale: float           # vertical distance between head and hips, pixels
    score: float
    visible: bool = True


def anchors(fr, caches, image, labels, small=False):
    candidates = []
    for index, cache in enumerate(caches):
        row = cache[fr.id]
        if row['sha256'] != fr.image_sha256:
            raise ValueError('Pose cache/image mismatch: ' + fr.id)
        for p in row['people']:
            k = np.asarray(p['points'])
            # COCO keypoint scores are heatmap logits, not probabilities of visibility.
            strength = min(k[5:7, 2].mean(), k[11:13, 2].mean(), k[:5, 2].max())
            tiny = small and index and p['score'] >= .45 and strength >= 2
            if not tiny and (p['score'] < .55 or strength < 0):
                continue
            head = np.median(k[:5, :2], axis=0)
            shoulder = k[5:7, :2].mean(axis=0)
            hip = k[11:13, :2].mean(axis=0)
            h = hip[1]-head[1]
            if h < 5 or not head[1] < shoulder[1] < hip[1] or abs(head[0]-hip[0]) > h:
                continue
            if index and (h > 33 or p['box'][1] <= 338 or p['box'][3] >= 590):
                continue
            pts = np.array([head, shoulder, (shoulder+hip)*.5])
            rad = max(1, round(.14*h))
            patches = []
            for u, v in np.rint(pts).astype(int):
                if not (rad <= u < image.shape[1]-rad and rad <= v < image.shape[0]-rad):
                    break
                patch = np.s_[v-rad:v+rad+1, u-rad:u+rad+1]
                mask = np.isin(labels[patch], [11, 12])
                if mask.mean() < .25:
                    break
                patches.append(np.median(image[patch][mask], axis=0))
            if len(patches) == 3:
                candidates.append(Anchor(pts, np.array(patches), h, p['score']))
            elif tiny and h <= 24:
                # For a tiny rider, segmentation may be all background. Allow
                # geometry with a real bike box, never appearance or coast.
                candidates.append(Anchor(pts, None, h, p['score'], False))
    keep = []
    for a in sorted(candidates, key=lambda a: (not a.visible, -a.score)):
        if all(np.linalg.norm(a.points[1]-b.points[1]) > .55*min(a.scale, b.scale) for b in keep):
            keep.append(a)
    return keep


def unique(edges):
    """Mutual nearest with an ambiguity margin on *both* sides."""
    for cost, i, j in edges:
        if all(c > cost+.18 for c, a, b in edges if (a == i) != (b == j)):
            yield i, j


@dataclass
class Profile:
    samples: list = field(default_factory=list)
    blocked: bool = False
    last: int = -1

    def template(self):
        return tuple(np.median(part, axis=0) for part in zip(*self.samples))


class RiderMemory:
    def __init__(self, small=False):
        self.small = small
        self.profiles = {}
        self.events = []

    def begin(self, fr, poses, raw, lab, meas, normal, height):
        self.fr, self.meas = fr, meas
        self.events, self.offsets = [], {}
        c = fr.calib
        n = c.T_cam_ego[:3, 2] if normal is None else normal
        self.grid = RoadGrid(c, n, height)
        self.f = c.K[1, 1]
        self.labels = cv2.resize(lab, (c.width, c.height), interpolation=cv2.INTER_NEAREST)
        self.people = anchors(fr, poses, cv2.imread(str(fr.image_path)), self.labels, self.small)
        self.front = [(m.box, m.zc) for m in meas if m.cls == 'Car' and m.score >= .35]
        for l, t, r, b, score, kind in raw:
            if kind in (5, 7) and score >= .45 and b < c.height-3:
                foot = self.grid.ground([[(l+r)/2, b]])[0]
                self.front.append(((l, t, r, b), self.depth(foot)))
        self.bikes = {}
        links = []
        for i, m in enumerate(meas):
            if m.cls != 'Scooter' or m.score < .2:
                continue
            l, t, r, b = m.box
            for x, y, u, v, score, kind in raw:
                if (kind in (1, 3) and abs(score-m.score) < .001 and abs(v-b) < .1
                        and x >= l-.1 and u <= r+.1):
                    self.bikes[i] = np.array([x, y, u, v])
                    break
            h = b-t
            if not m.rider or i not in self.bikes or h < 15:
                continue
            for j, a in enumerate(self.people):
                x, y = a.points[1]
                if (l <= x <= r and .08 < (y-t)/h < .5 and .14 < a.scale/h < .65
                        and a.points[2, 1] < b-.18*h):
                    links.append((abs(x-(l+r)/2)/h + abs((y-t)/h-.24), i, j))
        self.links = dict(unique(links))

    def depth(self, xyz):
        return float(self.grid.R[2] @ (xyz-self.grid.camera))

    def cover(self, box, z):
        """Count foreground vehicle pixels only where depth order agrees."""
        l, t, r, b = np.rint(box).astype(int)
        if l < 0 or t < 0 or r > self.grid.width or b > self.grid.height or r <= l or b <= t:
            return 0.
        mask = np.zeros((b-t, r-l), bool)
        for rect, front_z in self.front:
            if not .2 < front_z < z-max(1., .05*z):
                continue
            x, y, u, v = np.rint(rect).astype(int)
            if x < r and y < b and u > l and v > t:
                mask[max(0, y-t):v-t, max(0, x-l):u-l] = True
        return float((mask & np.isin(self.labels[t:b, l:r], [13, 14, 15])).mean())

    def weak_ok(self, i):
        if i not in self.links:
            return False
        m = self.meas[i]
        return self.cover(self.bikes[i], m.zc) < .2

    def learn(self, tr, i):
        if i not in self.links or tr.cls != 'Scooter' or (tr in self.profiles and self.profiles[tr].blocked):
            return
        m, a = self.meas[i], self.people[self.links[i]]
        l, t, r, b = m.box
        s = m.zc/self.f
        if (not a.visible or m.score < .5 or min(l, t, self.grid.width-r, self.grid.height-b) < 4
                or not 1.1 < (b-t)*s < 2.3 or self.cover(self.bikes[i], m.zc) > .12):
            return
        centre = self.grid.project(m.xyz)[0]
        body = (self.bikes[i]-np.tile(centre, 2))*s
        profile = self.profiles.setdefault(tr, Profile())
        profile.samples.append((body, (a.points-centre)*s, a.scale*s, a.colour))
        profile.samples = profile.samples[-7:]
        profile.last = self.fr.index

    def predict(self, tr, T):
        # The Kalman prior has already advanced along historical world velocity.
        xyz = transform(T, tr.x[:3])[0]
        z = self.depth(xyz)
        if not 4 < z < 65:
            return None
        body, offsets, span, colour = self.profiles[tr].template()
        scale = self.f/z
        centre = self.grid.project(xyz)[0]
        box = body*scale + np.tile(centre, 2)
        return xyz, z, centre, box, centre + offsets*scale, span*scale, colour

    def evidence(self, pred, a):
        xyz, z, centre, box, pts, span, colour = pred
        # Back-project the median upper-body displacement at the predicted
        # depth. A head near the horizon cannot determine range by itself.
        shift = np.median(a.points-pts, axis=0)
        rays = cv2.undistortPoints(np.array([centre, centre+shift])[:, None, :],
                                   self.grid.K, self.grid.D)[:, 0, :]
        delta = self.grid.R[:2].T @ (z*(rays[1]-rays[0]))
        delta[2] = self.grid.surface(xyz[:2]+delta[:2])[0, 2]-self.grid.surface(xyz[:2])[0, 2]
        offset = np.linalg.norm(delta[:2])
        appearance = float(np.mean(abs(colour-a.colour)))
        scale = abs(np.log(a.scale/span))
        return offset, appearance, scale, delta

    def associate(self, tracks, pairs, orig, T):
        """Check returns before updating the filter. Never steal a paired box."""
        self.profiles = {tr: p for tr, p in self.profiles.items()
                         if tr in tracks and self.fr.index-p.last <= 24 and tr.cls == 'Scooter'}
        waiting, veto, returns, support = {}, set(), [], []
        assigned = dict(pairs)
        for ti, tr in enumerate(tracks):
            profile = self.profiles.get(tr)
            if not profile or len(profile.samples) < 2 or not tr.active or tr.out_id is None:
                continue
            pred = self.predict(tr, T)
            if pred is None:
                continue
            xyz, z, _, box, _, _, _ = pred
            cover = self.cover(box, z)
            if cover >= .22:
                profile.blocked = True
            if not profile.blocked:
                continue
            waiting[ti] = pred
            self.events.append(('blocked', tr.uid, tr.out_id, cover, box.tolist()))
            if not tr.tsu and ti in assigned:
                continue
            for j, i in enumerate(orig):
                if i not in self.links or not self.people[self.links[i]].visible:
                    continue
                m = self.meas[i]
                off, app, scale, _ = self.evidence(pred, self.people[self.links[i]])
                observed = self.bikes[i]
                ratio = (observed[2:]-observed[:2]) / np.maximum(1., box[2:]-box[:2])
                size = float(np.max(abs(np.log(np.maximum(.01, ratio)))))
                distance = np.linalg.norm(m.xyz[:2]-xyz[:2])
                good = (off < 1.25 and app < 45 and scale < .55 and size < .65
                        and distance < max(2., .12*z))
                if assigned.get(ti) == j:
                    reject = (off > 1.6 and (app > 50 or size > .75)) or (app > 85 and scale > .55)
                    if reject:
                        veto.add((ti, j))
                    decision = 'veto' if reject else 'verified' if good else 'uncertain'
                    self.events.append((decision, tr.uid, tr.out_id, off, app, size, i))
                elif good and ti not in assigned and j not in assigned.values():
                    returns.append((off + app/45 + size + scale, ti, j))
        pairs = [pair for pair in pairs if pair not in veto]
        for ti, j in unique(returns):
            pairs.append((ti, j))
            tr = tracks[ti]
            self.events.append(('rejoined', tr.uid, tr.out_id, orig[j]))
        matched = dict(pairs)
        claimed = set(self.links.values())
        for ti, pred in waiting.items():
            tr = tracks[ti]
            if ti in matched:
                if self.cover(pred[3], pred[1]) < .12:
                    self.profiles[tr].blocked = False
                continue
            if (not tr.last_out or tr.age-tr.last_hit_age > 8 or self.cover(pred[3], pred[1]) < .22
                    or np.trace(tr.P[:3, :3]) > 6.25):
                continue
            for j, a in enumerate(self.people):
                if not a.visible or j in claimed:
                    continue
                off, app, scale, _ = self.evidence(pred, a)
                if off < .65 and app < 38 and scale < .45:
                    support.append((off + app/45 + scale, ti, j))
        for ti, j in unique(support):
            tr = tracks[ti]
            delta = self.evidence(waiting[ti], self.people[j])[-1]
            self.offsets[tr] = .5*delta
            self.events.append(('support', tr.uid, tr.out_id, j, delta.tolist()))
        return pairs
