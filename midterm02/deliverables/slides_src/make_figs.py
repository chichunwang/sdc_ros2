#!/usr/bin/env python3
"""Evidence figures for the presentation (read-only on runs; no GT) -> deliverables/slides_assets/.

Style follows the Midterm01 deck: white background, navy text, grey-blue "before", orange "after".
Labels are English because the container has no CJK font; the slide text explains them in Chinese.

  scripts/dev.sh exec python deliverables/slides_src/make_figs.py outputs/cache/slides && cp outputs/cache/slides/* deliverables/slides_assets/

  fig_scale_height.png : LoGeR scale / visual scale (D5 / D2 speed) vs LoGeR camera height, 100-frame means (dev47 method)
  fig_loop_topview.png : D6 (no start-end loop) vs D8 (coarse pose graph + DROID refine), start / end marked
  fig_opposite_dz.png  : height difference of the 158 opposite-direction revisit pairs, D8 vs P1
  track2_topview.png   : D2 (Public 3.318) vs final (0.152)
  mast3r_road_pair.jpg : MASt3R facing pair, matches on the road
  fig_distortion.png   : self-calibrated radial distortion (curve + field on a Track2 frame)
  fig_height_clouds.png: LoGeR clouds of two frames whose estimated camera height differs (side view + image)
  fig_opposite_pair.jpg: outbound / return images of one opposite-direction pair
  fig_crosslap_matches.jpg : SIFT + RANSAC matches between two laps at a loop pair
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from lap_consistency import umeyama  # noqa: E402

OUT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'deliverables/slides_assets')   # container mounts deliverables/ read-only
OUT.mkdir(exist_ok=True)
RUN = ROOT / 'outputs/run'
ROUTE_M = 2100.0
NAVY, SLATE, BEFORE, AFTER, GRID = '#192D3C', '#567286', '#9AABB8', '#E8892B', '#D4E1EA'
RUNS = dict(D2='track02_full_2611171900', D5='track02_full_2611171922', D6='track02_full_2611171938',
            D8='track02_full_2611172006', P1='track02_full_2611172340', final='track02_full_2611190611')
plt.rcParams.update({'font.size': 11, 'text.color': NAVY, 'axes.labelcolor': SLATE, 'xtick.color': SLATE,
                     'ytick.color': SLATE, 'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6, 'legend.frameon': False})
stats = {}


def load(name):
    rows = list(csv.reader(open(RUN / RUNS[name] / 'result_2.csv')))[1:]
    return np.array([[float(x) for x in q[1:]] for q in rows]).reshape(-1, 4, 4)


def metric(X):
    """Route length scaled to 2.1 km (Track2 has no IMU, so metres are approximate)."""
    return X * ROUTE_M / np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1))


def aligned(name, ref):
    X = metric(load(name)[:, :3, 3])
    s, R, t = umeyama(X, ref)
    return s * X @ R.T + t


def clean(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def save(fig, fn):
    fig.tight_layout()
    fig.savefig(OUT / fn, dpi=220, facecolor='white', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


# common frame: final trajectory in metres, "up" = mean LoGeR ground normal (dev53), horizontal basis for top views
Tf = load('final')
F = metric(Tf[:, :3, 3])
nrm = np.load(ROOT / 'outputs/cache/dev53_normals.npy')
ok = np.all(np.isfinite(nrm[:, 1:]), 1)
up = np.einsum('nij,nj->ni', Tf[nrm[ok, 0].astype(int), :3, :3], nrm[ok, 1:]).mean(0)
up /= np.linalg.norm(up)
h1 = np.cross(up, [1.0, 0, 0])
h1 /= np.linalg.norm(h1)
h2 = np.cross(up, h1)
top = lambda X: ((X - F[0]) @ h1, (X - F[0]) @ h2)  # noqa: E731

# 1. LoGeR scale drift follows its own camera-height estimate (dev47)
h = np.array([float(r['height']) if r['height'] not in ('', 'nan') else np.nan
              for r in csv.DictReader(open(ROOT / 'outputs/cache/dev47_height.csv'))])
v5 = np.linalg.norm(np.diff(load('D5')[:, :3, 3], axis=0), axis=1)
v2 = np.linalg.norm(np.diff(load('D2')[:, :3, 3], axis=0), axis=1)
W, k = 100, np.ones(100)
r52 = np.convolve(v5, k, 'same') / np.maximum(np.convolve(v2, k, 'same'), 1e-9)
r52 /= np.nanmedian(r52)
hv, hm = np.where(np.isfinite(h), h, 0.0), np.isfinite(h).astype(float)
hs = np.convolve(hv, k, 'same') / np.maximum(np.convolve(hm, k, 'same'), 1e-9) / np.nanmedian(h)
n = min(len(r52), len(hs))
moving = np.convolve(v2, k, 'same') / W > 0.3 * np.median(v2)
m = moving[:n] & np.isfinite(hs[:n]) & (np.convolve(hm, k, 'same')[:n] > 30)
corr = float(np.corrcoef(r52[:n][m], hs[:n][m])[0, 1])
stats['scale_height_corr'] = corr
fig, ax = plt.subplots(figsize=(8.4, 2.8))
x = np.arange(n)
ax.plot(x, np.where(m, hs[:n], np.nan), color=NAVY, lw=1.8, label='LoGeR camera height  (÷ median)')
ax.plot(x, np.where(m, r52[:n], np.nan), color=AFTER, lw=1.8, label='LoGeR scale ÷ visual scale  (D5 ÷ D2 speed)')
ax.axhline(1, color=SLATE, lw=0.8)
ax.set_ylim(0.72, 1.4)
ax.set_xlabel('frame (100-frame mean)')
ax.set_ylabel('ratio')
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), fontsize=10, ncol=2)
ax.text(0.98, 0.95, 'correlation %.3f' % corr, transform=ax.transAxes, ha='right', va='top', fontsize=13, color=NAVY,
        weight='bold')
clean(ax)
save(fig, 'fig_scale_height.png')

# 2. start-end loop: D6 vs D8, each Sim(3)-aligned to the final
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for name, col, ls, lab in (('D6', BEFORE, '--', 'D6  before'), ('D8', AFTER, '-', 'D8  coarse pose graph + DROID refine')):
    X = aligned(name, F)
    gap = float(np.linalg.norm(metric(load(name)[:, :3, 3])[0] - metric(load(name)[:, :3, 3])[-1]))
    stats['start_end_gap_' + name] = gap
    ax.plot(*top(X), color=col, lw=1.7, ls=ls, label='%s   start–end %.1f m' % (lab, gap), zorder=3)
    for idx, mk in ((0, 'o'), (-1, 's')):
        ax.plot(*top(X[idx:idx + 1] if idx == 0 else X[-1:]), mk, color=col, mec=NAVY, ms=8, zorder=4)
ax.set_aspect('equal')
ax.set_xlabel('m')
ax.plot([], [], 'o', color='white', mec=NAVY, ms=8, label='start')
ax.plot([], [], 's', color='white', mec=NAVY, ms=8, label='end')
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), fontsize=10, ncol=2)
clean(ax)
save(fig, 'fig_loop_topview.png')

# 3. opposite-direction revisits: same road, driven both ways -> height difference should be ~0
E = dict(np.load(RUN / RUNS['P1'] / 'debug/edges.npz'))
ij = E['opp_ij'].astype(int)
dz_D8 = None
fig, ax = plt.subplots(figsize=(8.4, 2.8))
for name, col, mk, lab in (('D8', BEFORE, 'o', 'D8  before'), ('P1', AFTER, 'o', 'P1  + opposite-pass registration')):
    X = aligned(name, F)
    dz = (X[ij[:, 0]] - X[ij[:, 1]]) @ up
    stats['opp_dz_median_abs_' + name] = float(np.median(np.abs(dz)))
    stats['opp_dz_max_abs_' + name] = float(np.max(np.abs(dz)))
    if name == 'D8':
        dz_D8 = dz
    ax.scatter(ij[:, 0], dz, s=16, color=col, edgecolor='white', lw=0.4, zorder=3,
               label='%s   median |Δh| %.2f m' % (lab, np.median(np.abs(dz))))
ax.axhline(0, color=SLATE, lw=0.8)
ax.set_xlabel('outbound frame of the pair')
ax.set_ylabel('outbound − return\nheight [m]')
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), fontsize=10, ncol=2)
clean(ax)
save(fig, 'fig_opposite_dz.png')

# 4. overall: D2 vs final
fig, ax = plt.subplots(figsize=(5.0, 3.6))
ax.plot(*top(aligned('D2', F)), color=BEFORE, lw=1.6, ls='--', label='D2  DROID + self-calibration   Public 3.318')
ax.plot(*top(F), color=AFTER, lw=2.0, label='Final  full-resolution BA   Public 0.152')
ax.plot(0, 0, 'o', color='white', mec=NAVY, ms=9, zorder=5)
ax.set_aspect('equal')
ax.set_xlabel('m')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=10)
clean(ax)
save(fig, 'track2_topview.png')

# 5. MASt3R facing pair (text header cropped off)
p = cv2.imread(str(RUN / 'track02_full_2611240040/analysis/22_pair_images/pair_a0185_b3928_even.jpg'))
cv2.imwrite(str(OUT / 'mast3r_road_pair.jpg'), p[112:425], [cv2.IMWRITE_JPEG_QUALITY, 90])

# ---------- extra pictures (camera images, point clouds, matches) ----------
sys.path.insert(0, str(ROOT / 'vslam'))
from gslam.dataset import Dataset  # noqa: E402
ds = Dataset(str(ROOT / 'data/data_VSLAM-T2/Track2/data'))
NAVY_BGR, ORANGE_BGR = (60, 45, 25), (43, 137, 232)


def tag(img, txt, scale=0.8):
    """White label strip at the top-left of an image (BGR, in place)."""
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (tw + 24, th + 22), (255, 255, 255), -1)
    cv2.putText(img, txt, (12, th + 11), cv2.FONT_HERSHEY_SIMPLEX, scale, NAVY_BGR, 2, cv2.LINE_AA)
    return img


def side_by_side(a, b, gap=14):
    return np.hstack([a, np.full((a.shape[0], gap, 3), 255, np.uint8), b])


# 6. self-calibrated radial distortion (Track1 E21_selfcalib full: doc/03) on a Track2 frame
cam = json.load(open(ROOT / 'data/data_VSLAM-T2/Track2/data/camera_info.json'))
fx, fy, Wd, Hd = cam['fx'], cam['fy'], cam['width'], cam['height']
cx, cy, k1, k2 = 719.9, 455.1, -0.0557, 0.0869
rc = np.hypot(max(cx, Wd - cx) / fx, max(cy, Hd - cy) / fy)
r = np.linspace(0, rc, 200)
shift = lambda rr: fx * rr * (k1 * rr ** 2 + k2 * rr ** 4)  # noqa: E731
stats['distortion_r05_px'] = float(shift(0.5))
fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.8), gridspec_kw=dict(width_ratios=[1, 1.45]))
ax[0].plot(r, shift(r), color=AFTER, lw=2.2)
ax[0].axhline(0, color=SLATE, lw=0.8)
ax[0].plot(0.5, shift(0.5), 'o', color=AFTER, mec=NAVY, ms=8)
ax[0].annotate('%.1f px at r = 0.5' % shift(0.5), (0.5, shift(0.5)), (0.12, -3.2), fontsize=10, color=NAVY,
               arrowprops=dict(arrowstyle='-', color=SLATE, lw=0.8))
ax[0].axvline(rc, color=SLATE, lw=0.8, ls=':')
ax[0].text(rc - 0.01, 1.0, 'image\ncorner', ha='right', fontsize=9, color=SLATE)
ax[0].set_xlabel('normalised radius r')
ax[0].set_ylabel('radial shift [px]')
clean(ax[0])
img = ds.load_image(1050)[:, :, ::-1]
u, v = np.meshgrid(np.linspace(70, Wd - 70, 13), np.linspace(60, Hd - 60, 8))
xn, yn = (u - cx) / fx, (v - cy) / fy
d = k1 * (xn ** 2 + yn ** 2) + k2 * (xn ** 2 + yn ** 2) ** 2
ax[1].imshow(img)
ax[1].quiver(u, v, fx * xn * d, fy * yn * d, color=AFTER, angles='xy', scale_units='xy', scale=1 / 25, width=0.005,
             edgecolor='white', linewidth=0.4)
ax[1].plot(cam['cx'], cam['cy'], 'x', color='white', ms=10, mew=2.5)
ax[1].plot(cx, cy, '+', color=AFTER, ms=13, mew=2.5)
ax[1].axis('off')   # legend (arrows x25, x official / + self-calibrated principal point) is in the slide caption
save(fig, 'fig_distortion.png')

# 7. LoGeR point clouds of two frames: the fixed camera "looks" higher or lower -> whole cloud scaled
hh = h / np.nanmedian(h)
cand = np.where(m)[0]


def ground_line(xyz):
    """Lower envelope of the cloud in the side view (5th percentile of up per 1 m bin, 3-18 m) -> slope, intercept."""
    z, u = xyz[:, 2], -xyz[:, 1]
    zc = np.arange(3.5, 18, 1.0)
    lo = np.array([np.percentile(u[(z > c - 0.5) & (z < c + 0.5)], 5) if np.sum((z > c - 0.5) & (z < c + 0.5)) > 30
                   else np.nan for c in zc])
    okb = np.isfinite(lo)
    return np.polyfit(zc[okb], lo[okb], 1) if okb.sum() > 4 else (np.nan, np.nan)


def pick(i):
    """Frame near i whose height matches the 100-frame mean and whose side view shows that height directly
    (ground level and at -h below the camera), so the picture and the number agree."""
    w = np.arange(max(0, i - 80), min(len(h), i + 81), 2)
    w = w[np.isfinite(h[w]) & (np.abs(hh[w] - hs[i]) < 0.05)]
    score = []
    for j in w:
        sl, ic = ground_line(ds.load_cloud(j)[0])
        score.append(abs(ic + h[j]) + 5 * abs(sl))
    return int(w[int(np.nanargmin(score))])


frames = [pick(cand[np.argmax(hs[cand])]), pick(cand[np.argmin(hs[cand])])]
stats['height_frames'] = frames
stats['height_values'] = [float(h[i]) for i in frames]
fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.8), sharey=True)
for a_, i in zip(ax, frames):
    xyz, _ = ds.load_cloud(i)
    sel = (np.abs(xyz[:, 0]) < 2.5) & (xyz[:, 2] > 1) & (xyz[:, 2] < 30) & (-xyz[:, 1] < 5)
    a_.scatter(xyz[sel, 2], -xyz[sel, 1], s=0.4, color=NAVY, alpha=0.25, rasterized=True)
    a_.plot([0, 8], [-h[i], -h[i]], color=AFTER, lw=2.5)   # near-field ground, where the height is measured
    a_.annotate('', (0.6, -h[i]), (0.6, 0), arrowprops=dict(arrowstyle='<->', color=AFTER, lw=2.2))
    a_.plot(0, 0, 's', color=AFTER, mec=NAVY, ms=9)
    a_.set_title('frame %d: camera height %.2f  (%.2f × median)' % (i, h[i], hh[i]), fontsize=11, color=NAVY)
    a_.set_xlabel('forward [LoGeR units]')
    ins = a_.inset_axes([0.62, 0.52, 0.37, 0.47])
    ins.imshow(ds.load_image(i)[:, :, ::-1])
    ins.axis('off')
    clean(a_)
ax[0].set_ylabel('up [LoGeR units]')
ax[0].set_ylim(-2.6, 5)
save(fig, 'fig_height_clouds.png')

# 8. one opposite-direction pair: same place, opposite viewing directions (largest D8 height difference)
a0, b0 = (int(q) for q in ij[int(np.argmax(np.abs(dz_D8)))])
stats['opposite_pair'] = [a0, b0]
ims = [tag(cv2.resize(ds.load_image(i), (720, 464), interpolation=cv2.INTER_AREA), txt)
       for i, txt in ((a0, 'outbound  frame %d' % a0), (b0, 'return  frame %d' % b0))]
cv2.imwrite(str(OUT / 'fig_opposite_pair.jpg'), side_by_side(*ims), [cv2.IMWRITE_JPEG_QUALITY, 88])

# 9. cross-lap matches at a loop pair (SIFT + RANSAC inliers): the observations BA ties together
sift = cv2.SIFT_create(4000)
best = None
same = E['same_ij'].astype(int)
for a1, b1 in np.sort(same, axis=1)[np.argsort(-np.abs(same[:, 0] - same[:, 1]))[:40:4]]:
    g = [cv2.cvtColor(cv2.resize(ds.load_image(i), (720, 464), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
         for i in (a1, b1)]
    (ka, da), (kb, db) = (sift.detectAndCompute(x_, None) for x_ in g)
    mm = [p for p, q in cv2.BFMatcher().knnMatch(da, db, k=2) if p.distance < 0.75 * q.distance]
    if len(mm) < 20:
        continue
    pa = np.float32([ka[p.queryIdx].pt for p in mm])
    pb = np.float32([kb[p.trainIdx].pt for p in mm])
    _, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
    inl = inl.ravel().astype(bool)
    if best is None or inl.sum() > best[0]:
        best = (int(inl.sum()), int(a1), int(b1), pa[inl], pb[inl])
n_in, a1, b1, pa, pb = best
stats['crosslap_pair'] = [a1, b1, n_in]
ims = [tag(cv2.resize(ds.load_image(i), (720, 464), interpolation=cv2.INTER_AREA), txt)
       for i, txt in ((a1, 'first pass  frame %d' % a1), (b1, 'later pass  frame %d' % b1))]
canvas = side_by_side(*ims)
pick = np.random.default_rng(0).permutation(len(pa))[:70]
for p, q in zip(pa[pick], pb[pick]):
    p2, q2 = (int(p[0]), int(p[1])), (int(q[0]) + 734, int(q[1]))
    cv2.line(canvas, p2, q2, ORANGE_BGR, 1, cv2.LINE_AA)
    for c in (p2, q2):
        cv2.circle(canvas, c, 4, ORANGE_BGR, -1, cv2.LINE_AA)
        cv2.circle(canvas, c, 4, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(str(OUT / 'fig_crosslap_matches.jpg'), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])

(OUT / 'fig_stats.json').write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
