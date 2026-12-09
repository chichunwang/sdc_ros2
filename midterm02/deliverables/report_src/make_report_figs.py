#!/usr/bin/env python3
"""Data figures for the Midterm02 E3 report (read-only on runs; no GT, no re-run of any SLAM step).

Style follows the Midterm01 report: serif text, light grid, teal / orange / green series, English labels
(the vslam container has no CJK font; the report captions explain each figure in Chinese).

  scripts/dev.sh exec python deliverables/report_src/make_report_figs.py outputs/cache/report_figs

Outputs (PNG, 200 dpi) and fig_stats.json with every number quoted in the report captions.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.ticker  # noqa: E402
import matplotlib.lines  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'vslam'))
from lap_consistency import umeyama  # noqa: E402
from gslam.dataset import Dataset  # noqa: E402

OUT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'outputs/cache/report_figs')
OUT.mkdir(parents=True, exist_ok=True)
RUN = ROOT / 'outputs/run'
for f in (ROOT / 'outputs/cache/report_fonts').glob('*.ttf'):
    font_manager.fontManager.addfont(str(f))

TEAL, ORANGE, GREEN, PURPLE, BEFORE = '#2A7F96', '#C8862E', '#5E8B57', '#9C5A8C', '#9FB4C2'
TEXT, AXIS, GRID = '#2F3B45', '#6F8494', '#E3E9EE'
plt.rcParams.update({
    'font.family': 'Liberation Serif', 'font.size': 10, 'mathtext.fontset': 'stix',
    'text.color': TEXT, 'axes.labelcolor': AXIS, 'axes.titlecolor': TEXT, 'axes.titlesize': 11,
    'xtick.color': AXIS, 'ytick.color': AXIS, 'axes.edgecolor': '#B9C6CF', 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.7, 'legend.frameon': True, 'legend.edgecolor': '#D5DEE4',
    'legend.fontsize': 9, 'axes.spines.top': False, 'axes.spines.right': False})
stats = {}

T1 = dict(D1='track01_full_2611161954_0002', D2='track01_full_2611161954', E21='track01_full_2611161931')
T2 = dict(D2='track02_full_2611171900', D5='track02_full_2611171922', D6='track02_full_2611171938',
          D8='track02_full_2611172006', P1='track02_full_2611172340', F1='track02_full_2611172344',
          learned='track02_full_2611190611', guided='track02_full_2611230042')
ROUTE = {1: 247.0, 2: 2100.0}   # official route lengths; trajectories have arbitrary scale, so metres are approximate


def load(run, track):
    rows = list(csv.reader(open(RUN / run / ('result_%d.csv' % track))))[1:]
    return np.array([[float(x) for x in q[1:]] for q in rows]).reshape(-1, 4, 4)


def metric(X, track):
    return X * ROUTE[track] / np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1))


def save(fig, fn):
    fig.savefig(OUT / fn, dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def frame_of(T, X):
    """Horizontal basis: up = smallest principal axis of the trajectory, signed by the cameras' up (-y in OpenCV)."""
    C = X - X.mean(0)
    up = np.linalg.svd(C, full_matrices=False)[2][2]
    if np.mean(-T[:, :3, 1] @ up) < 0:
        up = -up
    Ch = C - np.outer(C @ up, up)
    h1 = np.linalg.svd(Ch, full_matrices=False)[2][0]   # main street direction -> x axis of the top view
    if (X[-1] - X[0]) @ h1 < 0 and abs((X[-1] - X[0]) @ h1) > 1e-6:
        h1 = -h1
    h2 = np.cross(up, h1)
    return up, h1, h2


# ---------------------------------------------------------------- 1. final trajectories (top view)
final = {1: load(T1['D2'], 1), 2: load(T2['learned'], 2)}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1, 2.1]))
for ax, tr in zip(axs, (1, 2)):
    T = final[tr]
    X = metric(T[:, :3, 3], tr)
    up, h1, h2 = frame_of(T, X)
    P = np.c_[(X - X[0]) @ h1, (X - X[0]) @ h2]
    seg = np.stack([P[:-1], P[1:]], 1)
    lc = LineCollection(seg, cmap='viridis', linewidth=2.0)
    lc.set_array(np.arange(len(seg)))
    ax.add_collection(lc)
    ax.plot(*P[0], 'o', mfc='white', mec='black', ms=7, zorder=5)
    ax.plot(*P[-1], 'x', color='black', ms=7, mew=1.6, zorder=5)
    ax.set_aspect('equal')
    ax.autoscale()
    ax.margins(0.06)
    ax.set_title('Track%d (%d frames)' % (tr, len(T)))
    ax.set_xlabel('x (m, approx.)')
    ax.set_ylabel('y (m, approx.)')
    cb = fig.colorbar(lc, ax=ax, orientation='horizontal', fraction=0.05, pad=0.2, aspect=30)
    cb.set_label('Frame index', color=AXIS)
    stats['traj_start_end_m_T%d' % tr] = float(np.linalg.norm(X[0] - X[-1]))
    # per-frame step and heading change of the submitted file
    step = np.linalg.norm(np.diff(X, axis=0), axis=1)
    ts = np.array([int(q[0]) for q in list(csv.reader(open(RUN / (T1['D2'] if tr == 1 else T2['learned'])
                                                              / ('result_%d.csv' % tr))))[1:]], dtype=np.int64)
    dt = np.diff(ts) / 1e9
    fw = T[:, :3, 2]
    yaw = np.unwrap(np.arctan2(fw @ h2, fw @ h1))
    dyaw = np.degrees(np.diff(yaw))
    final[tr] = dict(T=T, X=X, up=up, step=step, dyaw=dyaw, yaw=np.degrees(yaw), speed=step / dt, yawrate=dyaw / dt)
    stats['dt_T%d' % tr] = dict(median=float(np.median(dt)), p5=float(np.percentile(dt, 5)),
                                p95=float(np.percentile(dt, 95)))
    stats['speed_T%d' % tr] = dict(median=float(np.median(step / dt)), max=float(np.max(step / dt)))
    stats['step_T%d' % tr] = dict(median=float(np.median(step)), p95=float(np.percentile(step, 95)),
                                  max=float(step.max()))
    stats['dyaw_T%d' % tr] = dict(median_abs=float(np.median(np.abs(dyaw))),
                                  p95_abs=float(np.percentile(np.abs(dyaw), 95)), max_abs=float(np.abs(dyaw).max()))
fig.tight_layout()
save(fig, 'fig_final_traj.png')

# ---------------------------------------------------------------- 2. per-frame changes of the submitted files
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.2), sharex='col')
for j, (tr, col) in enumerate(((1, TEAL), (2, ORANGE))):
    d = final[tr]
    axs[0, j].plot(d['step'], color=BEFORE, lw=0.5, label='step per frame (m)')
    axs[0, j].plot(d['speed'] * 0.1, color=col, lw=0.9, label='speed x 0.1 s (from timestamps)')
    axs[0, j].set_title('Track%d' % tr)
    axs[1, j].plot(d['yawrate'], color=col, lw=0.8)
    axs[1, j].set_xlabel('Frame index')
axs[0, 0].set_ylabel('m (approx.)')
axs[1, 0].set_ylabel('Yaw rate (deg/s)')
fig.legend(handles=[matplotlib.lines.Line2D([], [], color=BEFORE, lw=1, label='step between adjacent frames'),
                    matplotlib.lines.Line2D([], [], color=TEXT, lw=1.2, label='speed x 0.1 s (step / timestamp interval)')],
           loc='upper center', ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, 'fig_final_changes.png')

# ---------------------------------------------------------------- 3. score evolution (Public; Private only where reported)
evo2 = [('D1  DROID-SLAM unchanged', 25.065), ('D2  + self-calibration', 3.318),
        ('D6  + height-normalised LoGeR depth', 2.481), ('D8  + coarse-to-fine loop closure', 1.466),
        ('P1  + opposite-pass constraints', 0.457), ('F1  + full-resolution SIFT BA', 0.254),
        ('F1 + weak-odom (BA graph gaps)', 0.242), ('F1 + SuperPoint/LightGlue', 0.152)]
evo1 = [('gslam 0.1.0  sparse loops', 0.369), ('gslam 0.2.0  dense loops + scale graph', 0.144),
        ('gslam 0.3.0  + bundle adjustment', 0.085), ('gslam 0.9.0  + self-calibration (E21)', 0.073),
        ('D1  DROID-SLAM unchanged', 0.085), ('D2  DROID + our self-calibration', 0.068)]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw=dict(width_ratios=[1.15, 1]))
for ax, evo, base, title, priv in ((axs[0], evo2, 0.658, 'Track2 Public ATE (log scale)', ('F1 + SuperPoint/LightGlue', 0.547)),
                                   (axs[1], evo1, 0.955, 'Track1 Public ATE', ('D2  DROID + our self-calibration', 0.063))):
    lab = [a for a, _ in evo][::-1]
    val = np.array([b for _, b in evo][::-1])
    cols = [BEFORE if v > base else TEAL for v in val]
    cols[0] = ORANGE
    y = np.arange(len(val))
    ax.barh(y, val, color=cols, height=0.62)
    for yy, v in zip(y, val):
        ax.text(v * 1.07 if ax is axs[0] else v + 0.012, yy, '%.3f' % v, va='center', fontsize=8.5, color=TEXT)
    ax.axvline(base, color=AXIS, ls='--', lw=1)
    ax.text(base * (1.04 if ax is axs[0] else 1.0) + (0 if ax is axs[0] else 0.01), -0.62, 'baseline %.3f' % base,
            color=AXIS, fontsize=8, va='bottom')
    ax.set_yticks(y)
    ax.set_yticklabels(lab, fontsize=8.5)
    ax.set_title(title)
    ax.grid(axis='y', visible=False)
    if ax is axs[0]:
        ax.set_xscale('log')
        ax.set_xlim(0.1, 60)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%g' % v))
    else:
        ax.set_xlim(0, 1.2)
    ax.set_ylim(-0.7, len(val) - 0.4)

fig.tight_layout()
save(fig, 'fig_score_evolution.png')

# ---------------------------------------------------------------- 4. self-calibrated radial distortion
cam = json.load(open(ROOT / 'data/data_VSLAM-T2/Track2/data/camera_info.json'))
fx, fy, Wd, Hd = cam['fx'], cam['fy'], cam['width'], cam['height']
cal = {'Track1 (E21 BA)': (719.9, 455.1, -0.0557, 0.0869),
       'Track2 (final BA)': None}
c2 = json.load(open(RUN / T2['learned'] / 'test_info.json'))['summary']['bundle']['calibration']
cal['Track2 (final BA)'] = (c2['cx'], c2['cy'], c2['k1'], c2['k2'])
stats['calib_T2_final'] = dict(cx=c2['cx'], cy=c2['cy'], k1=c2['k1'], k2=c2['k2'])
stats['calib_official'] = dict(cx=cam['cx'], cy=cam['cy'])
cx, cy, k1, k2 = cal['Track1 (E21 BA)']
rc = np.hypot(max(cx, Wd - cx) / fx, max(cy, Hd - cy) / fy)
r = np.linspace(0, rc, 200)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1, 1.45]))
for (name, (cx_, cy_, k1_, k2_)), col, ls in zip(cal.items(), (TEAL, ORANGE), ('-', '--')):
    sh = fx * r * (k1_ * r ** 2 + k2_ * r ** 4)
    ax[0].plot(r, sh, color=col, lw=1.8, ls=ls, label=name)
    stats['distortion_r05_px_' + name.split()[0]] = float(fx * 0.5 * (k1_ * 0.25 + k2_ * 0.0625))
ax[0].axhline(0, color=AXIS, lw=0.8)
ax[0].axvline(rc, color=AXIS, lw=0.8, ls=':')
ax[0].text(rc - 0.03, 1.0, 'image\ncorner', ha='right', fontsize=8, color=AXIS)
ax[0].set_xlabel('normalised radius r')
ax[0].set_ylabel('radial shift (px)')
ax[0].legend(loc='lower left', fontsize=8)
ds2 = Dataset(str(ROOT / 'data/data_VSLAM-T2/Track2/data'))
img = ds2.load_image(1050)[:, :, ::-1]
u, v = np.meshgrid(np.linspace(70, Wd - 70, 13), np.linspace(60, Hd - 60, 8))
xn, yn = (u - cx) / fx, (v - cy) / fy
d = k1 * (xn ** 2 + yn ** 2) + k2 * (xn ** 2 + yn ** 2) ** 2
ax[1].imshow(img)
ax[1].quiver(u, v, fx * xn * d, fy * yn * d, color=ORANGE, angles='xy', scale_units='xy', scale=1 / 25, width=0.005,
             edgecolor='white', linewidth=0.4)
ax[1].plot(cam['cx'], cam['cy'], 'x', color='white', ms=9, mew=2.2)
ax[1].plot(cx, cy, '+', color=ORANGE, ms=12, mew=2.2)
ax[1].axis('off')
fig.tight_layout()
save(fig, 'fig_distortion.png')

# ---------------------------------------------------------------- 5. LoGeR scale follows its own camera height (dev47 data)
h = np.array([float(q['height']) if q['height'] not in ('', 'nan') else np.nan
              for q in csv.DictReader(open(ROOT / 'outputs/cache/dev47_height.csv'))])
v5 = np.linalg.norm(np.diff(load(T2['D5'], 2)[:, :3, 3], axis=0), axis=1)
v2 = np.linalg.norm(np.diff(load(T2['D2'], 2)[:, :3, 3], axis=0), axis=1)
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
stats['height_ratio_range'] = [float(np.nanmin(hs[:n][m])), float(np.nanmax(hs[:n][m]))]
fig = plt.figure(figsize=(7.0, 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.45, wspace=0.12)
hh = h / np.nanmedian(h)
frames = [82, 3492]   # same frames as the presentation (fig_stats.json); heights 1.48 and 0.82 x median
stats['height_frames'] = {str(i): float(hh[i]) for i in frames}
for j, i in enumerate(frames):
    a_ = fig.add_subplot(gs[0, j])
    xyz, _ = ds2.load_cloud(i)
    sel = (np.abs(xyz[:, 0]) < 2.5) & (xyz[:, 2] > 1) & (xyz[:, 2] < 30) & (-xyz[:, 1] < 5)
    a_.scatter(xyz[sel, 2], -xyz[sel, 1], s=0.35, color=TEAL, alpha=0.25, rasterized=True)
    a_.plot([0, 8], [-h[i], -h[i]], color=ORANGE, lw=2.2)
    a_.annotate('', (0.6, -h[i]), (0.6, 0), arrowprops=dict(arrowstyle='<->', color=ORANGE, lw=1.8))
    a_.plot(0, 0, 's', color=ORANGE, mec=TEXT, ms=7)
    a_.set_title('frame %d: camera height %.2f (%.2f x median)' % (i, h[i], hh[i]), fontsize=9.5)
    a_.set_xlabel('forward (LoGeR units)')
    a_.set_ylim(-2.6, 5)
    if j == 0:
        a_.set_ylabel('up (LoGeR units)')
    else:
        a_.set_yticklabels([])
    ins = a_.inset_axes([0.6, 0.52, 0.39, 0.47])
    ins.imshow(ds2.load_image(i)[:, :, ::-1])
    ins.axis('off')
a_ = fig.add_subplot(gs[1, :])
x = np.arange(n)
a_.plot(x, np.where(m, hs[:n], np.nan), color=TEAL, lw=1.6, label='LoGeR camera height / median')
a_.plot(x, np.where(m, r52[:n], np.nan), color=ORANGE, lw=1.6, label='LoGeR scale / visual scale (D5 / D2 speed)')
a_.axhline(1, color=AXIS, lw=0.8)
a_.set_ylim(0.6, 1.42)
a_.set_xlabel('Frame index (100-frame mean)')
a_.set_ylabel('ratio')
a_.legend(loc='lower left', ncol=2, fontsize=8.5)
a_.text(0.99, 0.93, 'correlation %.3f' % corr, transform=a_.transAxes, ha='right', va='top', fontsize=10,
        color=TEXT, weight='bold')
save(fig, 'fig_loger_height.png')

# ---------------------------------------------------------------- 6. start-end loop: D6 vs D8 aligned to the final
F = metric(load(T2['learned'], 2)[:, :3, 3], 2)
up, h1, h2 = frame_of(load(T2['learned'], 2), F)
top = lambda X: ((X - F[0]) @ h1, (X - F[0]) @ h2)  # noqa: E731


def aligned(run):
    X = metric(load(run, 2)[:, :3, 3], 2)
    s, R, t = umeyama(X, F)
    return s * X @ R.T + t, X


fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[2.2, 1]))
for name, col, ls, lab in (('D6', BEFORE, '--', 'D6 (no start-end loop)'), ('D8', ORANGE, '-', 'D8 coarse PGO + DROID refine')):
    Xa, Xm = aligned(T2[name])
    gap = float(np.linalg.norm(Xm[0] - Xm[-1]))
    stats['start_end_gap_' + name] = gap
    for ax in axs:
        ax.plot(*top(Xa), color=col, lw=1.5, ls=ls, label='%s, start-end %.1f m' % (lab, gap))
        ax.plot(*top(Xa[:1]), 'o', mfc='white', mec=col, ms=7, mew=1.6)
        ax.plot(*top(Xa[-1:]), 's', mfc=col, mec=TEXT, ms=6)
for ax in axs:
    ax.set_aspect('equal')
    ax.set_xlabel('m (approx.)')
axs[0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=2, fontsize=8)
axs[1].set_xlim(-40, 30)
axs[1].set_ylim(-35, 35)
axs[1].set_title('zoom: start (circle) and end (square)', fontsize=9.5)
fig.tight_layout()
save(fig, 'fig_loop.png')

# ---------------------------------------------------------------- 7. opposite-direction revisits
E = dict(np.load(RUN / T2['P1'] / 'debug/edges.npz'))
ij = E['opp_ij'].astype(int)
fig = plt.figure(figsize=(7.0, 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.3, wspace=0.03)
dz = {}
for name in ('D8', 'P1', 'learned'):
    Xa, _ = aligned(T2[name])
    dz[name] = (Xa[ij[:, 0]] - Xa[ij[:, 1]]) @ up
    stats['opp_dz_median_abs_' + name] = float(np.median(np.abs(dz[name])))
    stats['opp_dz_max_abs_' + name] = float(np.max(np.abs(dz[name])))
a0, b0 = 1185, 2895
for j, (i, txt) in enumerate(((a0, 'outbound frame %d' % a0), (b0, 'return frame %d' % b0))):
    a_ = fig.add_subplot(gs[0, j])
    a_.imshow(ds2.load_image(i)[:, :, ::-1])
    a_.set_title(txt, fontsize=9.5)
    a_.axis('off')
a_ = fig.add_subplot(gs[1, :])
for name, col, lab in (('D8', BEFORE, 'D8 before'), ('P1', ORANGE, 'P1 + opposite-pass registration')):
    a_.scatter(ij[:, 0], dz[name], s=13, color=col, edgecolor='white', lw=0.3, zorder=3,
               label='%s, median |dh| %.2f m' % (lab, np.median(np.abs(dz[name]))))
a_.axhline(0, color=AXIS, lw=0.8)
a_.set_xlabel('outbound frame of the pair')
a_.set_ylabel('outbound - return height (m)')
a_.legend(loc='lower left', fontsize=8.5, ncol=2)
stats['opp_pairs'] = int(len(ij))
save(fig, 'fig_opposite.png')

# ---------------------------------------------------------------- 8. cross-lap matches + BA size
sift = cv2.SIFT_create(4000)
a1, b1 = 730, 1814   # pair used in the presentation (fig_stats.json crosslap_pair)
g = [cv2.cvtColor(cv2.resize(ds2.load_image(i), (720, 464), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
     for i in (a1, b1)]
(ka, da), (kb, db) = (sift.detectAndCompute(x_, None) for x_ in g)
mm = [p for p, q in cv2.BFMatcher().knnMatch(da, db, k=2) if p.distance < 0.75 * q.distance]
pa = np.float32([ka[p.queryIdx].pt for p in mm])
pb = np.float32([kb[p.trainIdx].pt for p in mm])
_, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
inl = inl.ravel().astype(bool)
pa, pb = pa[inl], pb[inl]
stats['crosslap_inliers'] = int(inl.sum())
ims = [cv2.resize(ds2.load_image(i), (720, 464), interpolation=cv2.INTER_AREA)[:, :, ::-1] for i in (a1, b1)]
canvas = np.hstack([ims[0], np.full((464, 14, 3), 255, np.uint8), ims[1]])
fig = plt.figure(figsize=(7.0, 4.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.35, wspace=0.45)
a_ = fig.add_subplot(gs[0, :])
a_.imshow(canvas)
pick = np.random.default_rng(0).permutation(len(pa))[:70]
for p, q in zip(pa[pick], pb[pick]):
    a_.plot([p[0], q[0] + 734], [p[1], q[1]], color=ORANGE, lw=0.6, alpha=0.9)
    a_.plot([p[0], q[0] + 734], [p[1], q[1]], 'o', color=ORANGE, mec='white', mew=0.4, ms=3)
a_.text(8, 22, 'first pass frame %d' % a1, color='white', fontsize=8.5, bbox=dict(fc=TEXT, ec='none', alpha=0.7))
a_.text(742, 22, 'later pass frame %d' % b1, color='white', fontsize=8.5, bbox=dict(fc=TEXT, ec='none', alpha=0.7))
a_.axis('off')
ba = {}
for name in ('F1', 'learned', 'guided'):
    b = json.load(open(RUN / T2[name] / 'test_info.json'))['summary']['bundle']
    ba[name] = b
stats['ba'] = {k: dict(tracks=v.get('tracks'), observations=v.get('observations'),
                       cross_lap=v.get('tracks_across_laps')) for k, v in ba.items()}
stats['ba']['guided']['cross_lap_after_guided'] = 184590   # test_info note: guided adds cross-lap tracks 130988 -> 184590
labels = ['F1\nSIFT', 'learned\n+SP/LG', 'guided\n+projection']
for j, (key, ttl, sc) in enumerate((('observations', 'BA observations (M)', 1e6), ('tracks', 'tracks (k)', 1e3),
                                    ('cross_lap', 'cross-lap tracks (k)', 1e3))):
    a_ = fig.add_subplot(gs[1, j])
    vals = [stats['ba'][k_][key] / sc for k_ in ('F1', 'learned', 'guided')]
    if key == 'cross_lap':
        vals[2] = 184590 / sc
    if key == 'observations':
        vals[2] = (stats['ba']['guided']['observations'] + 885101) / sc   # note: guided adds 885101 observations
    a_.bar(range(3), vals, color=[BEFORE, ORANGE, TEAL], width=0.62)
    for xx, vv in enumerate(vals):
        a_.text(xx, vv, ('%.1f' if sc == 1e6 else '%.0f') % vv, ha='center', va='bottom', fontsize=8)
    a_.set_xticks(range(3))
    a_.set_xticklabels(labels, fontsize=7.5)
    a_.set_title(ttl, fontsize=9.5)
    a_.set_ylim(0, max(vals) * 1.22)
    a_.grid(axis='x', visible=False)
save(fig, 'fig_ba.png')

# ---------------------------------------------------------------- 9. attempts that did not beat the selected 0.152
tried = [('D5 raw LoGeR depth prior', 11.463), ('E21 own gslam on Track2', 12.487), ('E27 gslam, height scale', 2.201),
         ('SuperPoint 8192 pts', 0.735), ('BA + road-height prior', 0.395), ('C1 component fusion', 0.289),
         ('R1 road pose graph after BA', 0.273), ('ALIKED instead of SuperPoint', 0.265),
         ('opposite edges sigma x0.03', 0.255), ('F5 MASt3R facing pairs', 0.239), ('F5 ablation', 0.231),
         ('F5b MASt3R facing pairs', 0.210), ('guided projection (E29)', 0.154)]
fig, ax = plt.subplots(figsize=(7.0, 3.4))
lab = [a for a, _ in tried][::-1]
val = np.array([b for _, b in tried][::-1])
y = np.arange(len(val))
cols = [TEAL if a.startswith('guided') else BEFORE for a in lab]
ax.barh(y, val, color=cols, height=0.62)
for yy, vv in zip(y, val):
    ax.text(vv * 1.06, yy, '%.3f' % vv, va='center', fontsize=8.5)
ax.axvline(0.152, color=ORANGE, lw=1.4)
ax.text(0.152, len(val) - 0.4, ' selected 0.152', color=ORANGE, fontsize=8.5, va='bottom')
ax.axvline(0.658, color=AXIS, lw=1, ls='--')
ax.text(0.658, len(val) - 0.4, ' baseline 0.658', color=AXIS, fontsize=8.5, va='bottom')
ax.set_xscale('log')
ax.set_xlim(0.1, 30)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%g' % v))
ax.set_yticks(y)
ax.set_yticklabels(lab, fontsize=8.5)
ax.set_xlabel('Track2 Public ATE (log scale, lower is better)')
ax.grid(axis='y', visible=False)
fig.tight_layout()
save(fig, 'fig_not_adopted.png')

# ---------------------------------------------------------------- 10. Public vs Private, and what a 421-frame window can see
L = metric(load(T2['learned'], 2)[:, :3, 3], 2)
G = metric(load(T2['guided'], 2)[:, :3, 3], 2)


def rms_after_sim3(A, B):
    s, R, t = umeyama(A, B)
    return float(np.sqrt(np.mean(np.sum((s * A @ R.T + t - B) ** 2, 1))))


starts = np.arange(0, len(L) - 421 + 1, 25)
win, rest = [], []
for s0 in starts:
    w = np.zeros(len(L), bool)
    w[s0:s0 + 421] = True
    win.append(rms_after_sim3(G[w], L[w]))
    rest.append(rms_after_sim3(G[~w], L[~w]))
win, rest = np.array(win), np.array(rest)
stats['guided_vs_learned'] = dict(window_median=float(np.median(win)), window_min=float(win.min()),
                                  window_max=float(win.max()), rest_median=float(np.median(rest)),
                                  whole=rms_after_sim3(G, L))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1, 1.35]))
cases = [('T1 D2\n(selected)', 0.068, 0.063), ('T2 learned\n(selected)', 0.152, 0.547),
         ('T2 guided\n(not selected)', 0.154, 0.419)]
xx = np.arange(3)
axs[0].bar(xx - 0.18, [c[1] for c in cases], 0.36, color=BEFORE, label='Public (~10%)')
axs[0].bar(xx + 0.18, [c[2] for c in cases], 0.36, color=ORANGE, label='Private (~90%, final)')
for x0, c in zip(xx, cases):
    axs[0].text(x0 - 0.18, c[1], '%.3f' % c[1], ha='center', va='bottom', fontsize=8)
    axs[0].text(x0 + 0.18, c[2], '%.3f' % c[2], ha='center', va='bottom', fontsize=8)
axs[0].set_xticks(xx)
axs[0].set_xticklabels([c[0] for c in cases], fontsize=8)
axs[0].set_ylabel('ATE after Sim(3) (m)')
axs[0].set_ylim(0, 0.78)
axs[0].legend(loc='upper left', fontsize=8)
axs[0].grid(axis='x', visible=False)
axs[1].plot(starts, rest, color=ORANGE, lw=1.6, label='rest of the route (median %.3f m)' % np.median(rest))
axs[1].plot(starts, win, color=TEAL, lw=1.6, label='421-frame window (median %.3f m)' % np.median(win))
axs[1].axhline(0.128, color=AXIS, ls='--', lw=1)
axs[1].text(1500, 0.133, 'actual Private gap 0.128 m', ha='center', fontsize=8, color=AXIS)
axs[1].set_xlabel('start frame of a 421-frame window')
axs[1].set_ylabel('guided vs learned RMS (m, approx.)')
axs[1].set_ylim(0, 0.4)
axs[1].legend(loc='upper left', fontsize=8)
fig.tight_layout()
save(fig, 'fig_private.png')

(OUT / 'fig_stats.json').write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
