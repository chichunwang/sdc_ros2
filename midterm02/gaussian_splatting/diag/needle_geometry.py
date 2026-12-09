#!/usr/bin/env python3
"""Helpers of diag/diag_needles.py and diag/diag_streak_attrib.py (no main): the "needle squash" hypothesis for the
dark leaf streaks, REJECTED on 2026-11-28 (squashing changes nothing visible; the streaks are hidden Gaussians, see
scripts/gsplat_novel_prune.py).

Idea that was tested: a Gaussian that is long along the training viewing ray projects to a small spot in every
training image, so the photometric loss never sees its length; from any other direction it shows as a blade.
Per Gaussian, from a pass over the training frames:
  M      contribution-weighted scatter of the unit viewing rays, sum_v w_v d_v d_v^T / sum_v w_v (sign-free)
  e, l1  top eigenvector / eigenvalue of M: the mean training viewing axis and how concentrated the views are
  sd     standard deviation of the Gaussian along e (the extent the training images never see)
  sp     largest standard deviation perpendicular to e (the extent the training images do see)
Squash: Sigma' = P Sigma P with P = I - (1 - a) e e^T and a = min(1, k sp / sd); the projection of Sigma onto the
plane perpendicular to e is unchanged (Pi P = Pi with Pi = I - e e^T), so the training views look (nearly) the same.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import gsplat_scene as G  # noqa: E402

dev = torch.device('cuda')


def contribution(sp, viewmat, K, w, h, aa):
    """Blending weight of every Gaussian summed over the image, sum_px T_i alpha_i (0 when hidden or outside)."""
    from gsplat import rasterization
    col = torch.zeros(len(sp['means']), 1, device=dev, requires_grad=True)
    out, _, _ = rasterization(
        means=sp['means'], quats=sp['quats'], scales=torch.exp(sp['scales']),
        opacities=torch.sigmoid(sp['opacities']), colors=col, viewmats=viewmat[None], Ks=K[None], width=w,
        height=h, packed=False, rasterize_mode='antialiased' if aa else 'classic')
    out.sum().backward()
    return col.grad[:, 0]


def view_scatter(sp, c2w, ids, K, W, H, aa, scale=0.5, thr=0.02, log_every=500):
    """Pass over the frames `ids`: summed contribution [N] and the contribution-weighted scatter of the unit viewing
    rays [N, 6] (xx, xy, xz, yy, yz, zz). Contributions below thr (pixels of the scaled render) are ignored."""
    N = len(sp['means'])
    w, h = int(W * scale), int(H * scale)
    Ks = torch.tensor(K, dtype=torch.float32, device=dev)
    Ks[:2] *= scale
    csum = torch.zeros(N, device=dev)
    S = torch.zeros(N, 6, device=dev)
    t0 = time.time()
    for k, i in enumerate(ids):
        vm = torch.linalg.inv(torch.tensor(c2w[i], dtype=torch.float32, device=dev))
        g = contribution(sp, vm, Ks, w, h, aa)
        with torch.no_grad():
            idx = torch.nonzero(g > thr)[:, 0]
            d = sp['means'][idx] - torch.tensor(c2w[i, :3, 3], dtype=torch.float32, device=dev)
            d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6)
            wi = g[idx]
            x, y, z = d.unbind(1)
            S.index_add_(0, idx, wi[:, None] * torch.stack([x * x, x * y, x * z, y * y, y * z, z * z], 1))
            csum.index_add_(0, idx, wi)
        if log_every and (k + 1) % log_every == 0:
            print(f'  view scatter {k + 1}/{len(ids)} frames, {time.time() - t0:.0f} s', flush=True)
    return csum, S


def view_axis(csum, S, chunk=1_000_000):
    """Top eigenvector e [N, 3] and eigenvalue l1 [N] of the normalised ray scatter (l1 = 0 where never seen)."""
    N = len(csum)
    e = torch.zeros(N, 3, device=dev)
    l1 = torch.zeros(N, device=dev)
    for s in range(0, N, chunk):
        c = csum[s:s + chunk]
        m = S[s:s + chunk] / c.clamp_min(1e-12)[:, None]
        M = torch.stack([m[:, 0], m[:, 1], m[:, 2], m[:, 1], m[:, 3], m[:, 4], m[:, 2], m[:, 4], m[:, 5]], 1).view(-1, 3, 3)
        lam, vec = torch.linalg.eigh(M.double())
        seen = c > 0
        e[s:s + chunk] = vec[:, :, 2].float() * seen[:, None]
        l1[s:s + chunk] = lam[:, 2].float() * seen
    return e, l1


def extents(sp, e, chunk=2_000_000):
    """(sd, sp): standard deviation of every Gaussian along e, and its largest standard deviation perpendicular to e
    (closed-form 2x2 eigenvalue in a basis of the plane perpendicular to e)."""
    N = len(e)
    sd = torch.zeros(N, device=dev)
    spp = torch.zeros(N, device=dev)
    for s in range(0, N, chunk):
        R = G.quat_to_rot(sp['quats'][s:s + chunk])
        s2 = torch.exp(2 * sp['scales'][s:s + chunk])
        ee = e[s:s + chunk]
        a = torch.where(ee[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], device=dev), torch.tensor([0, 0, 1.0], device=dev))
        u = torch.nn.functional.normalize(torch.cross(ee, a, dim=1), dim=1)
        v = torch.cross(ee, u, dim=1)
        pe, pu, pv = (torch.einsum('nij,ni->nj', R, x) for x in (ee, u, v))     # R^T x: coordinates in the Gaussian's axes
        q = lambda x, y: (s2 * x * y).sum(1)                                      # noqa: E731  x^T Sigma y
        A, B, C_ = q(pu, pu), q(pu, pv), q(pv, pv)
        sd[s:s + chunk] = q(pe, pe).clamp_min(0).sqrt()
        spp[s:s + chunk] = ((A + C_) / 2 + (((A - C_) / 2) ** 2 + B ** 2).sqrt()).clamp_min(0).sqrt()
    return sd, spp


def mat_to_quat(R):
    """Rotation matrices [N, 3, 3] -> quaternions [N, 4] (w, x, y, z), Shepperd's method (largest diagonal term)."""
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    cand = []
    s = (1 + tr).clamp_min(1e-12).sqrt() * 2
    cand.append(torch.stack([s / 4, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s], 1))
    s = (1 + m00 - m11 - m22).clamp_min(1e-12).sqrt() * 2
    cand.append(torch.stack([(m21 - m12) / s, s / 4, (m01 + m10) / s, (m02 + m20) / s], 1))
    s = (1 + m11 - m00 - m22).clamp_min(1e-12).sqrt() * 2
    cand.append(torch.stack([(m02 - m20) / s, (m01 + m10) / s, s / 4, (m12 + m21) / s], 1))
    s = (1 + m22 - m00 - m11).clamp_min(1e-12).sqrt() * 2
    cand.append(torch.stack([(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, s / 4], 1))
    k = torch.stack([tr, m00, m11, m22], 1).argmax(1)
    q = torch.stack(cand, 1)[torch.arange(len(R), device=R.device), k]
    return torch.nn.functional.normalize(q, dim=1)


def squash(sp, e, alpha, chunk=1_000_000):
    """New (scales, quats): Sigma' = P Sigma P, P = I - (1 - alpha) e e^T, for the rows with alpha < 1; the other rows
    keep their exact parameters. Returns also the max relative reconstruction error of Sigma' (self-check)."""
    scales, quats = sp['scales'].clone(), sp['quats'].clone()
    rows = torch.nonzero(alpha < 1)[:, 0]
    err = 0.0
    eye = torch.eye(3, device=dev, dtype=torch.float64)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        R = G.quat_to_rot(sp['quats'][r]).double()
        s2 = torch.exp(2 * sp['scales'][r].double())
        Sig = (R * s2[:, None, :]) @ R.transpose(1, 2)
        ee = e[r].double()
        P = eye - (1 - alpha[r].double())[:, None, None] * ee[:, :, None] * ee[:, None, :]
        Sig2 = P @ Sig @ P
        lam, vec = torch.linalg.eigh(Sig2)
        flip = torch.linalg.det(vec) < 0
        vec[flip, :, 0] *= -1
        lam = lam.clamp_min(1e-20)
        q = mat_to_quat(vec)
        scales[r] = (0.5 * torch.log(lam)).float()
        quats[r] = q.float()
        R3 = G.quat_to_rot(q.float()).double()
        Sig3 = (R3 * torch.exp(2 * scales[r].double())[:, None, :]) @ R3.transpose(1, 2)
        nrm = Sig2.flatten(1).norm(dim=1).clamp_min(1e-30)
        err = max(err, float(((Sig3 - Sig2).flatten(1).norm(dim=1) / nrm).max()))
    return scales, quats, err
