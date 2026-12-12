#!/usr/bin/env python3
"""Signed error table of the DAv2 network depth cue on Dev (M02 GT), for the optical-flow static band (analysis).

For a static object the flow ratio rho equals z_net / z_true - 1, i.e. the network depth error alone. The lift's
sig_net table (scripts/calibrate_lift.py, sig_fit) is 1.4826 x median |log(z_net / z_true)| per range bin: a spread
about ZERO, so the network's one-sided compression of far depths (median -0.12 at 35 m, -0.26 at 43 m for cars) is
folded into a symmetric value (0.17 / 0.36). This script refits the same pairs (same detections, same GT matching,
same inlier rule, same affine s_net / b_net and same range bins as calibrate_lift.py) with a signed model per bin:

    knots = median z,  mu = median log error,  s_lo = q50 - q16,  s_hi = q84 - q50   (each floored at 0.02)

Prints a ready-to-paste FLOW_NET_ERR entry per class. Development GT is used for calibration only.

  python scripts/t2/net_err_signed.py [--det yolo11x_1440] [--depth dav2L_518]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from calibrate_lift import collect, ground_depth  # noqa: E402
from mot import lift as L  # noqa: E402

BINS = [0, 10, 20, 30, 40, 80]       # = calibrate_lift.sig_fit


def signed_fit(z, rel):
    ks, mu, lo, hi = [], [], [], []
    for a, b in zip(BINS[:-1], BINS[1:]):
        m = (z >= a) & (z < b) & np.isfinite(rel)
        if m.sum() >= 8:
            q16, q50, q84 = np.percentile(rel[m], [16, 50, 84])
            ks.append(round(float(np.median(z[m])), 1))
            mu.append(round(float(q50), 3))
            lo.append(round(float(max(q50 - q16, 0.02)), 3))
            hi.append(round(float(max(q84 - q50, 0.02)), 3))
    return tuple(ks), tuple(mu), tuple(lo), tuple(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det', default='yolo11x_1440')
    ap.add_argument('--depth', default='dav2L_518')
    a = ap.parse_args()
    rows, c = collect(a.det, a.depth)
    import pandas as pd
    df = pd.DataFrame(rows)
    geom = L.LiftParams().geom
    for cls in ['Car', 'Scooter']:
        d = df[(df.cls == cls) & (df.kind == 'T')].copy()
        g0 = geom[cls]
        # calibrate_lift's inlier rule: the median of the rough cues within 30 % of the GT depth
        zh = g0.H / d.hn
        zn = g0.s_net * d.net
        zg = ground_depth(c, d.nbx.values, d.nby.values, g0.h_ground, g0.off)
        med = np.nanmedian(np.c_[zh, zn, zg], axis=1)
        d = d[(np.abs(med - d.zc) / d.zc < 0.3).values]
        z = d.zc.values
        rel = np.log((g0.s_net * d.net.values + g0.b_net) / z)
        ks, mu, lo, hi = signed_fit(z, rel)
        print("    '%s': (%s, %s, %s, %s)," % (cls, ks, mu, lo, hi))
        print('      # check: sig_net in lift %s' % (g0.sig_net,))


if __name__ == '__main__':
    main()
