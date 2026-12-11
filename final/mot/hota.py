"""3D centre-distance HOTA, own implementation aligned with the official Local Evaluator
(data/track02/dataset_track02/development/metric.py, adapter U2R V1.3 on top of native TrackEval HOTA).

Per class, per sequence and separately for each of the 19 alphas (0.05 ... 0.95):
  1. predictions, TRACK and IGNORE objects outside the scope (ROI + distorted FOV) are dropped;
  2. TRACK protection: maximum-cardinality one-to-one matching between TRACK objects and
     predictions with s = max(0, 1 - d / 4 m) >= alpha (closer pairs preferred among equal cardinality);
  3. every unprotected prediction within 2 m (fixed, independent of alpha) of a same-class IGNORE
     object is removed, again maximum-cardinality one-to-one;
  4. native TrackEval HOTA with this single alpha runs on the filtered stream: global alignment
     score from soft co-occurrence, per-frame Hungarian matching on alignment * similarity, a pair
     is a TP when s >= alpha.  The alignment is recomputed per alpha because the stream differs.
Sequences are combined by summing TP/FN/FP and TP-weighting AssA; the score is
100 * (mean_alpha HOTA(Car) + mean_alpha HOTA(Scooter)) / 2.

Prediction track IDs are relabelled by a content signature before scoring (official V1.3
canonical tie-break), so exact geometric ties are broken the same way as the official scorer.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.99, 0.05)  # same float values as the official scorer
MAX_DIST = 4.0
IGNORE_RADIUS = 2.0
EPS = np.finfo(float).eps
CLASSES = ('Car', 'Scooter')


def distances(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 3)
    b = np.asarray(b, dtype=float).reshape(-1, 3)
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)


def similarity(gt_xyz, pr_xyz, max_dist=MAX_DIST):
    return np.maximum(0.0, 1.0 - distances(gt_xyz, pr_xyz) / max_dist)


def _max_card_matching(d, allowed):
    """Maximum-cardinality one-to-one matching; among those, prefer small distances."""
    if min(d.shape, default=0) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    score = np.where(allowed, 1e6 + (4 - np.minimum(d, 4)) / 4, 0.0)
    r, c = linear_sum_assignment(-score)
    ok = allowed[r, c]
    return r[ok], c[ok]


def filter_stream(frames, alpha):
    """Steps 2-3 for one alpha. frames[t] = (gt_xyz, ign_xyz, pr_ids, pr_xyz), all in scope.
    Returns the kept prediction indices per frame and the number of IGNORE-absorbed predictions."""
    kept, absorbed = [], 0
    for gxyz, ixyz, _, pxyz in frames:
        n = len(pxyz)
        d = distances(gxyz, pxyz)
        _, pc = _max_card_matching(d, np.maximum(0.0, 1.0 - d / MAX_DIST) >= alpha - EPS)
        free = np.setdiff1d(np.arange(n), pc)
        if len(free) and len(ixyz):
            di = distances(ixyz, pxyz[free])
            _, fc = _max_card_matching(di, di <= IGNORE_RADIUS + 1e-12)
            removed = free[fc]
        else:
            removed = np.zeros(0, int)
        absorbed += len(removed)
        kept.append(np.setdiff1d(np.arange(n), removed))
    return kept, absorbed


def native_hota(gt_frames, pr_frames, alpha):
    """Native TrackEval HOTA.score_sequence for a single alpha.
    gt_frames[t] = (ids, xyz); pr_frames[t] = (ids, xyz). IDs are mapped in sorted order."""
    gmap = {s: i for i, s in enumerate(sorted({i for ids, _ in gt_frames for i in ids}))}
    pmap = {s: i for i, s in enumerate(sorted({i for ids, _ in pr_frames for i in ids}))}
    G, P = len(gmap), len(pmap)
    n_gt = sum(len(ids) for ids, _ in gt_frames)
    n_pr = sum(len(ids) for ids, _ in pr_frames)
    out = dict(TP=0.0, FN=0.0, FP=0.0, AssA_sum=0.0, LocA_sum=0.0)
    if n_pr == 0:
        out['FN'] = float(n_gt)
        return out
    if n_gt == 0:
        out['FP'] = float(n_pr)
        return out
    data = []
    potential = np.zeros((G, P))
    gt_cnt = np.zeros((G, 1))
    pr_cnt = np.zeros((1, P))
    for (gids, gxyz), (pids, pxyz) in zip(gt_frames, pr_frames):
        g = np.array([gmap[i] for i in gids], dtype=int)
        p = np.array([pmap[i] for i in pids], dtype=int)
        sim = similarity(gxyz, pxyz)
        denom = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
        soft = np.zeros_like(sim)
        mask = denom > 0 + EPS
        soft[mask] = sim[mask] / denom[mask]
        potential[g[:, None], p[None, :]] += soft
        gt_cnt[g] += 1
        pr_cnt[0, p] += 1
        data.append((g, p, sim))
    align = potential / (gt_cnt + pr_cnt - potential)
    matches = np.zeros((G, P))
    for g, p, sim in data:
        if len(g) == 0:
            out['FP'] += len(p)
            continue
        if len(p) == 0:
            out['FN'] += len(g)
            continue
        rows, cols = linear_sum_assignment(-(align[g[:, None], p[None, :]] * sim))
        ok = sim[rows, cols] >= alpha - EPS
        r, c = rows[ok], cols[ok]
        out['TP'] += len(r)
        out['FN'] += len(g) - len(r)
        out['FP'] += len(p) - len(r)
        out['LocA_sum'] += sim[r, c].sum()
        matches[g[r], p[c]] += 1
    ass = matches / np.maximum(1, gt_cnt + pr_cnt - matches)
    out['AssA_sum'] = float(np.sum(matches * ass))
    return out


def eval_sequence(frames):
    """Single class, single sequence, already restricted to the scope.
    frames[t] = dict(gt_ids, gt_xyz, ign_xyz, pr_ids, pr_xyz). Returns per-alpha sums."""
    A = len(ALPHAS)
    res = {k: np.zeros(A) for k in ('TP', 'FN', 'FP', 'AssA_sum', 'LocA_sum', 'absorbed')}
    packed = [(f['gt_xyz'], f['ign_xyz'], f['pr_ids'], f['pr_xyz']) for f in frames]
    gt_frames = [(f['gt_ids'], f['gt_xyz']) for f in frames]
    for a, alpha in enumerate(ALPHAS):
        kept, absorbed = filter_stream(packed, alpha)
        pr_frames = [([f['pr_ids'][j] for j in k], f['pr_xyz'][k]) for f, k in zip(frames, kept)]
        h = native_hota(gt_frames, pr_frames, alpha)
        for key in ('TP', 'FN', 'FP', 'AssA_sum', 'LocA_sum'):
            res[key][a] = h[key]
        res['absorbed'][a] = absorbed
    return res


def finalize(parts):
    """Combine per-sequence sums into HOTA metrics (per alpha and averaged over alphas)."""
    A = len(ALPHAS)
    tot = {k: sum((p[k] for p in parts), np.zeros(A)) for k in ('TP', 'FN', 'FP', 'AssA_sum', 'LocA_sum', 'absorbed')}
    TP, FN, FP = tot['TP'], tot['FN'], tot['FP']
    DetA = TP / np.maximum(1.0, TP + FN + FP)
    DetRe = TP / np.maximum(1.0, TP + FN)
    DetPr = TP / np.maximum(1.0, TP + FP)
    AssA = tot['AssA_sum'] / np.maximum(1.0, TP)
    LocA = np.maximum(1e-10, tot['LocA_sum']) / np.maximum(1e-10, TP)
    LocA[TP == 0] = 1.0
    HOTA_a = np.sqrt(DetA * AssA)
    return dict(HOTA=float(HOTA_a.mean()), DetA=float(DetA.mean()), AssA=float(AssA.mean()),
                LocA=float(LocA.mean()), DetRe=float(DetRe.mean()), DetPr=float(DetPr.mean()),
                HOTA_alpha=HOTA_a, DetA_alpha=DetA, AssA_alpha=AssA, LocA_alpha=LocA,
                TP=TP, FN=FN, FP=FP, absorbed=tot['absorbed'])


def canonical_ids(pframes):
    """Official V1.3 tie-break: rank each track by its sorted (frame, cls, x, y, z) signature."""
    sig = {}
    for t, objs in enumerate(pframes):
        for o in objs:
            sig.setdefault(o[0], []).append((t, o[1], float(o[2]), float(o[3]), float(o[4])))
    for v in sig.values():
        v.sort()
    order = sorted(sig, key=lambda k: sig[k])
    return {k: 'p%06d' % r for r, k in enumerate(order)}


def evaluate(gt, pred, scope=None):
    """Score whole sequences of one track.

    gt[seq]   = list over frames of lists of dict(id, cls, xyz, status) with status TRACK or IGNORE
                (not-annotated objects such as long-term parked vehicles are simply absent).
    pred[seq] = list over frames of lists of (track_id, cls, x, y, z).
    scope     = None, or scope(seq, xyz (n,3)) -> bool mask applied to GT, IGNORE and predictions
                (use geometry.scope_from_calibration for the official scope).
    Returns dict(score, Car=metrics, Scooter=metrics).
    """
    out = {}
    canon = {seq: canonical_ids(pred.get(seq, [])) for seq in gt}
    for cls in CLASSES:
        parts = []
        for seq, gframes in gt.items():
            pframes = pred.get(seq, [[] for _ in gframes])
            if len(pframes) != len(gframes):
                raise ValueError('%s: %d GT frames vs %d predicted frames' % (seq, len(gframes), len(pframes)))
            frames = []
            for gobjs, pobjs in zip(gframes, pframes):
                trk = [o for o in gobjs if o['cls'] == cls and o['status'] == 'TRACK']
                ign = [o for o in gobjs if o['cls'] == cls and o['status'] == 'IGNORE']
                prs = sorted(((canon[seq][o[0]], o[2:5]) for o in pobjs if o[1] == cls), key=lambda x: x[0])
                gxyz = np.array([o['xyz'] for o in trk], dtype=float).reshape(-1, 3)
                ixyz = np.array([o['xyz'] for o in ign], dtype=float).reshape(-1, 3)
                pxyz = np.array([x[1] for x in prs], dtype=float).reshape(-1, 3)
                if scope is not None:
                    gk, ik, pk = scope(seq, gxyz), scope(seq, ixyz), scope(seq, pxyz)
                else:
                    gk, ik, pk = (np.ones(len(x), bool) for x in (gxyz, ixyz, pxyz))
                frames.append(dict(gt_ids=[str(o['id']) for o, k in zip(trk, gk) if k], gt_xyz=gxyz[gk],
                                   ign_xyz=ixyz[ik], pr_ids=[x[0] for x, k in zip(prs, pk) if k], pr_xyz=pxyz[pk]))
            parts.append(eval_sequence(frames))
        out[cls] = finalize(parts)
    out['score'] = 100.0 * (out['Car']['HOTA'] + out['Scooter']['HOTA']) / 2.0
    return out
