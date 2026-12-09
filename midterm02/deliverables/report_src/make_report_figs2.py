#!/usr/bin/env python3
"""Three more data figures for the Midterm02 E3 report (read-only on runs and data; no GT, no re-run of any SLAM step).

  scripts/dev.sh exec python deliverables/report_src/make_report_figs2.py outputs/cache/report_figs

  fig_imu_gyro.png      Track1: heading over 5 s against the gyro (independent referee), and its order vs Public
  fig_step_changes.png  Track2: where along the route each processing step moved the trajectory
  fig_ghosting.png      Track2: LoGeR structure of the outbound and return passes at opposite revisits (ghosting)

Same style as make_report_figs.py.  Numbers go to fig_stats2.json.  Public scores are only drawn to show how a referee
relates to the leaderboard; nothing here tunes a parameter.
"""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from lap_consistency import umeyama  # noqa: E402
import opposite_pgo as op  # noqa: E402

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
ROUTE2 = 2100.0   # official Track2 route length; trajectories have arbitrary scale, so metres are approximate


def save(fig, fn):
    fig.savefig(OUT / fn, dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def load(path):
    rows = list(csv.reader(open(path)))[1:]
    return np.array([int(r[0]) for r in rows]), np.array([[float(x) for x in r[1:]] for r in rows]).reshape(-1, 4, 4)


# ---------------------------------------------------------------- A. Track1: heading against the gyro
# Same metric as outputs/cache/dev126_heading_vs_gyro.py (doc/03 "Track1：鳥瞰圖分析、三圈疊合與陀螺儀航向"):
# per-frame yaw about gravity-up, gyro bias and scale fitted to each trajectory (2 numbers), then RMS over the route of
# (trajectory - gyro) yaw increment over 50 frames (~5 s).
D1 = ROOT / 'data/data_VSLAM-T1/Track1/data'
T1 = {'D2': ('track01_full_2611161954', 0.068), 'D8': ('track01_full_2611172017', 0.070),
      'E21': ('track01_full_2611161931', 0.073), 'F1': ('track01_full_2611180023', 0.074),
      'E22': ('track01_full_2611161952', 0.077), 'F1+learned': ('track01_full_2611221557', 0.077),
      'D1': ('track01_full_2611161954_0002', 0.085), 'basic BA': ('track01_full_2611161129', 0.085)}
H = 50
GYRO_OFFSET = -0.02   # s, camera-IMU time offset (dev120)


def gyro_rotations(ct):
    info = json.load(open(D1 / 'camera_info.json'))
    imu = np.loadtxt(D1 / 'imu.csv', delimiter=',', skiprows=1, dtype=np.float64)
    it = np.array([int(r.split(',')[0]) for r in open(D1 / 'imu.csv').read().split('\n')[1:] if r])
    o = np.argsort(it, kind='stable')
    it, w = it[o], imu[o, 5:8] @ np.array(info['R_cam_imu']).T
    t = (it - it[0]) / 1e9
    dq = Rotation.from_rotvec(0.5 * (w[1:] + w[:-1]) * np.diff(t)[:, None]).as_matrix()
    Rs = [np.eye(3)]
    for m in dq:
        Rs.append(Rs[-1] @ m)
    return Slerp(t, Rotation.from_matrix(np.array(Rs)))((ct - it[0]) / 1e9 + GYRO_OFFSET).as_matrix()


def yaw(R, up):
    f = R[:, :, 2] - np.outer(R[:, :, 2] @ up, up)
    e1 = np.cross(up, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return np.unwrap(np.arctan2(f @ e2, f @ e1))


tr1 = {n: load(RUN / r / 'result_1.csv') for n, (r, _) in T1.items()}
ct = tr1['D2'][0]
assert all(np.array_equal(c, ct) for c, _ in tr1.values())
up = np.mean([-T[:, :3, 1].mean(0) for _, T in tr1.values()], axis=0)
up /= np.linalg.norm(up)
Rg = gyro_rotations(ct)
M = np.einsum('nij,nkj->ik', tr1['D2'][1][:, :3, :3], Rg)
U, _, Vt = np.linalg.svd(M)
A = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
dg = np.diff(yaw(np.einsum('ij,njk->nik', A, Rg), up))
err, gyro_inc = {}, None
for n, (_, T) in tr1.items():
    yy = yaw(T[:, :3, :3], up)
    c, *_ = np.linalg.lstsq(np.c_[np.ones_like(dg), dg], np.diff(yy), rcond=None)
    g = np.r_[0, np.cumsum(c[0] + c[1] * dg)]
    err[n] = np.degrees((yy[H:] - yy[:-H]) - (g[H:] - g[:-H]))
    if n == 'D2':
        gyro_inc = np.degrees(g[H:] - g[:-H])
rms = {n: float(np.sqrt(np.mean(e ** 2)) * 1e3) for n, e in err.items()}
pub = np.array([T1[n][1] for n in T1])
rho = float(np.corrcoef(rankdata([rms[n] for n in T1]), rankdata(pub))[0, 1])
stats['gyro_heading_5s_millideg'] = rms
stats['gyro_heading_spearman_public'] = rho

fig = plt.figure(figsize=(7.2, 3.1))
gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[3, 1], hspace=0.08, wspace=0.28)
x = np.arange(len(gyro_inc)) + H // 2
ax = fig.add_subplot(gs[0, 0])
ax.plot(x, err['D1'], color=ORANGE, lw=0.8, label='D1  DROID, official intrinsics  (RMS %.0f mdeg)' % rms['D1'])
ax.plot(x, err['D2'], color=TEAL, lw=0.8, label='D2  DROID + self-calibration  (RMS %.0f mdeg)' % rms['D2'])
ax.axhline(0, color=AXIS, lw=0.8)
ax.set_ylim(-0.8, 2.0)
ax.set_ylabel('trajectory - gyro (deg)')
ax.set_title('5 s heading change against the gyro', fontsize=10)
ax.tick_params(labelbottom=False)
ax.legend(loc='upper left', fontsize=7.8)
ax2 = fig.add_subplot(gs[1, 0], sharex=ax)
ax2.fill_between(x, 0, np.abs(gyro_inc), color=BEFORE, lw=0)
ax2.set_ylabel('|gyro, 5 s|\n(deg)', fontsize=8)
ax2.set_xlabel('Frame index')
ax2.set_ylim(0, None)
ax = fig.add_subplot(gs[:, 1])
for n in T1:
    col = TEAL if n == 'D2' else ORANGE if n == 'D1' else BEFORE
    ax.scatter(rms[n], T1[n][1], s=42, color=col, edgecolor='white', lw=0.6, zorder=3)
    off = {'E22': (5, -10), 'basic BA': (-5, -12), 'D1': (-5, 5), 'F1+learned': (5, 3)}.get(n, (5, -3))
    ax.annotate(n, (rms[n], T1[n][1]), xytext=off, textcoords='offset points', fontsize=8,
                ha='right' if n in ('basic BA', 'D1') else 'left')
ax.set_xlim(60, 480)
ax.set_xlabel('heading vs gyro, 5 s RMS (millideg)')
ax.set_ylabel('Track1 Public ATE (m)')
ax.set_ylim(0.064, 0.089)
ax.text(0.04, 0.96, 'Spearman %.2f' % rho, transform=ax.transAxes, va='top', fontsize=10, weight='bold')
save(fig, 'fig_imu_gyro.png')

# ---------------------------------------------------------------- B. Track2: where each step moved the route
T2 = dict(D2='track02_full_2611171900', D6='track02_full_2611171938', D8='track02_full_2611172006',
          P1='track02_full_2611172340', F1='track02_full_2611172344', learned='track02_full_2611190611')
STEPS = [('D2', 'D6', 'height-normalised LoGeR depth', 3.318, 2.481), ('D6', 'D8', 'coarse-to-fine loop closure', 2.481, 1.466),
         ('D8', 'P1', 'opposite-pass constraints', 1.466, 0.457), ('P1', 'F1', 'full-resolution SIFT BA', 0.457, 0.254),
         ('F1', 'learned', 'SuperPoint / LightGlue in BA', 0.254, 0.152)]


def metric(X):
    return X * ROUTE2 / np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1))


P = {k: metric(load(RUN / r / 'result_2.csv')[1][:, :3, 3]) for k, r in T2.items()}
Tf = load(RUN / T2['learned'] / 'result_2.csv')[1]
F = P['learned']
C = F - F.mean(0)
upf = np.linalg.svd(C, full_matrices=False)[2][2]
if np.mean(-Tf[:, :3, 1] @ upf) < 0:
    upf = -upf
Ch = C - np.outer(C @ upf, upf)
h1 = np.linalg.svd(Ch, full_matrices=False)[2][0]
h2 = np.cross(upf, h1)
XY = np.c_[(F - F[0]) @ h1, (F - F[0]) @ h2]
seg = np.stack([XY[:-1], XY[1:]], 1)
cmap = plt.get_cmap('magma_r')
moves = {}
fig = plt.figure(figsize=(7.2, 6.0))
gs = fig.add_gridspec(3, 2, hspace=0.42, wspace=0.04)
for k, (a, b, what, pa, pb) in enumerate(STEPS):
    s, R, t = umeyama(P[a], P[b])
    d = np.linalg.norm(s * P[a] @ R.T + t - P[b], axis=1)
    moves['%s->%s' % (a, b)] = dict(rms=float(np.sqrt(np.mean(d ** 2))), p95=float(np.percentile(d, 95)),
                                    max=float(d.max()), argmax=int(d.argmax()), median=float(np.median(d)))
    ax = fig.add_subplot(gs[k // 2, k % 2])
    norm = matplotlib.colors.Normalize(0, d.max())   # per step: shows WHERE; panel (f) compares HOW MUCH
    ax.plot(*XY.T, color='#D9E1E7', lw=3.4, solid_capstyle='round', zorder=1)
    lc = LineCollection(seg, cmap=cmap, norm=norm, linewidth=2.1, zorder=2)
    lc.set_array(0.5 * (d[1:] + d[:-1]))
    ax.add_collection(lc)
    ax.plot(*XY[0], 'o', mfc='white', mec=TEXT, ms=5, zorder=4)
    ax.plot(*XY[d.argmax()], marker='*', color=TEXT, mec='white', ms=10, zorder=5)
    ax.set_aspect('equal')
    ax.autoscale()
    ax.margins(0.03)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title('(%s) %s \u2192 %s: %s\nRMS %.2f m, max %.1f m;  Public %.3f \u2192 %.3f'
                 % ('abcde'[k], a, b, what, moves['%s->%s' % (a, b)]['rms'], d.max(), pa, pb), fontsize=8.8)
    cax = ax.inset_axes([0.03, 0.1, 0.36, 0.035])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
    cb.set_ticks([0, d.max() / 2, d.max()])
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%.1f' % v if v else '0'))
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label('move (m)', fontsize=7.5, color=AXIS, labelpad=1)
    cb.outline.set_edgecolor('#B9C6CF')
pos = gs[2, 1].get_position(fig)
ax = fig.add_axes([pos.x0 + 0.1, pos.y0 + 0.035, pos.width - 0.11, pos.height - 0.07])
names = ['%s->%s' % (a, b) for a, b, *_ in STEPS]
rr = [moves[n]['rms'] for n in names]
yy = np.arange(len(names))[::-1]
ax.barh(yy, rr, color=[ORANGE if v > 5 else TEAL for v in rr], height=0.6)
for y0, v in zip(yy, rr):
    ax.text(v * 1.12, y0, '%.2f m' % v, va='center', fontsize=8)
ax.set_xscale('log')
ax.set_xlim(0.3, 40)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%g' % v))
ax.set_yticks(yy)
ax.set_yticklabels([n.replace('->', ' \u2192 ') for n in names], fontsize=8.5)
ax.grid(axis='y', visible=False)
ax.set_xlabel('RMS move after Sim(3) (m, approx., log)', fontsize=8.5)
ax.set_title('(f) how much each step moved the route', fontsize=8.8)
stats['step_moves_m'] = moves
save(fig, 'fig_step_changes.png')

# ---------------------------------------------------------------- C. Track2: ghosting at opposite revisits
# Same measurement as outputs/cache/dev109_map_sharpness.py: at each opposite revisit (pair list of dev107, fixed
# before any of these runs was compared) the LoGeR points of each pass's approach frames go into the world with the
# method's own poses (opposite_pgo._cloud: self-calibrated rays, LoGeR height scale); only structure 0.4-2.6 above the
# ground (trunks, poles, walls, parked cars) within 10 units of the site is kept, voxelised at 0.1.
# overlap = share of points with a point of the other pass within 0.2 (mean of both directions; higher = sharper).
SITE_R, VOX, TOL, H_LO, H_HI = 10.0, 0.1, 0.2, 0.4, 2.6
GHOST = [('D8', 'D8 (before)'), ('P1', 'P1 (+ opposite-pass constraints)'), ('learned', 'final (learned BA)')]
SITES = [(1165, 2925), (1435, 2665)]
D8RUN = RUN / T2['D8']
data2 = ROOT / 'data/data_VSLAM-T2/Track2/data'


def setup(run):
    info = json.load(open(run / 'test_info.json'))
    cal = (info.get('summary', {}).get('bundle') or {}).get('calibration') or \
        json.load(open(D8RUN / 'test_info.json'))['parameters']['calibration']
    ci = json.load(open(data2 / 'camera_info.json'))
    K0 = np.array([[ci['fx'], 0, ci['cx']], [0, ci['fy'], ci['cy']], [0, 0, 1.0]])
    K = K0.copy()
    K[0, 2], K[1, 2] = cal['cx'], cal['cy']
    op.Ctx.K0, op.Ctx.Kc, op.Ctx.dist, op.Ctx.data = K0, K, np.array([cal['k1'], cal['k2'], 0, 0, 0.0]), data2
    op.Ctx.hs = np.array([float(r['depth_scale']) for r in csv.DictReader(open(D8RUN / 'debug/loger_height.csv'))])
    op.Ctx.ts, op.Ctx.T = op.load_poses(run / 'result_2.csv')
    u = -op.Ctx.T[:, :3, 1].mean(0)
    op.Ctx.up = u / np.linalg.norm(u)


def pass_points(c, m):
    T, u = op.Ctx.T, op.Ctx.up
    out = []
    for i in range(max(0, c - op.APPROACH), c + 1, op.STRIDE):
        Q = op._cloud(i, 15.0)
        h = (Q - T[i, :3, 3]) @ u + 1.0            # height above the ground under camera i (camera height ~1 unit)
        q = Q - m
        horiz = np.linalg.norm(q - np.outer(q @ u, u), axis=1)
        out.append(Q[(h > H_LO) & (h < H_HI) & (horiz < SITE_R)])
    Q = np.concatenate(out)
    if len(Q) == 0:
        return Q
    _, idx = np.unique(np.floor(Q / VOX).astype(np.int64), axis=0, return_index=True)
    return Q[idx]


def site(pair, keep=False):
    a, b = pair
    T = op.Ctx.T
    m = 0.5 * (T[a, :3, 3] + T[b, :3, 3])
    A, B = pass_points(a, m), pass_points(b, m)
    if len(A) < 300 or len(B) < 300:
        return None
    da = cKDTree(B).query(A, distance_upper_bound=1.0)[0]
    db = cKDTree(A).query(B, distance_upper_bound=1.0)[0]
    ov = float(0.5 * (np.mean(da < TOL) + np.mean(db < TOL)))
    return (ov, A, B, m) if keep else ov


pairs = [tuple(p) for p in json.load(open(ROOT / 'outputs/cache/dev107/F1weak.json'))['pairs']]
ov, shown, unit_m = {}, {}, {}
for name, _ in GHOST:
    setup(RUN / T2[name])
    unit_m[name] = ROUTE2 / np.sum(np.linalg.norm(np.diff(op.Ctx.T[:, :3, 3], axis=0), axis=1))
    with Pool(12) as pool:
        ov[name] = pool.map(site, pairs, chunksize=1)
    for pr in SITES:
        o, A, B, m = site(pr, keep=True)
        T = op.Ctx.T
        f = T[pr[0], :3, 2] - (T[pr[0], :3, 2] @ op.Ctx.up) * op.Ctx.up
        f /= np.linalg.norm(f)
        g = np.cross(op.Ctx.up, f)
        to2 = lambda X: np.c_[(X - m) @ f, (X - m) @ g] * unit_m[name]  # noqa: E731
        cam = [to2(T[max(0, c - op.APPROACH):c + 1, :3, 3]) for c in pr]
        shown[name, pr] = (o, to2(A), to2(B), cam)
ok = [k for k in range(len(pairs)) if all(ov[n][k] is not None for n, _ in GHOST)]
stats['ghost_sites'] = dict(pairs=len(pairs), valid=len(ok), unit_m={k: float(v) for k, v in unit_m.items()},
                            median_overlap={n: float(np.median([ov[n][k] for k in ok])) for n, _ in GHOST},
                            sharper_than_D8={n: int(sum(ov[n][k] > ov['D8'][k] for k in ok)) for n, _ in GHOST[1:]},
                            shown={'%d-%d' % pr: {n: shown[n, pr][0] for n, _ in GHOST} for pr in SITES})
cache = ROOT / 'outputs/cache/dev109/cache.json'
if cache.exists():   # consistency with the dev109 numbers quoted in doc/03 (same pairs, same metric)
    C = json.load(open(cache))
    for n in ('D8', 'P1'):
        key = 'outputs/run/' + T2[n]
        if key in C:
            dd = [abs(C[key][k][0] - ov[n][k]) for k in range(len(pairs)) if C[key][k] and ov[n][k] is not None]
            stats['ghost_sites']['max_diff_vs_dev109_' + n] = float(max(dd))

fig = plt.figure(figsize=(7.2, 6.9))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.78], hspace=0.34, wspace=0.06)
for r, pr in enumerate(SITES):
    for c, (name, label) in enumerate(GHOST):
        o, A, B, cam = shown[name, pr]
        ax = fig.add_subplot(gs[r, c])
        ax.scatter(*A.T, s=0.25, color=TEAL, alpha=0.35, lw=0, rasterized=True)
        ax.scatter(*B.T, s=0.25, color=ORANGE, alpha=0.35, lw=0, rasterized=True)
        ax.plot(*cam[0].T, color=TEAL, lw=1.4)
        ax.plot(*cam[1].T, color=ORANGE, lw=1.4)
        ax.plot(*cam[0][-1], '>', color=TEAL, ms=5)
        ax.plot(*cam[1][-1], '<', color=ORANGE, ms=5)
        ax.set_aspect('equal')
        lim = SITE_R * unit_m[name] * 1.02
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color('#D5DEE4')
        if r == 0:
            ax.set_title(label, fontsize=9.2)
        ax.text(0.03, 0.97, 'overlap %.2f' % o, transform=ax.transAxes, va='top', fontsize=8.5, weight='bold',
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))
        if c == 0:
            ax.set_ylabel('frames %d / %d' % pr, fontsize=8.5)
            ax.plot([-lim * 0.9, -lim * 0.9 + 5], [-lim * 0.88] * 2, color=TEXT, lw=2)
            ax.text(-lim * 0.9 + 2.5, -lim * 0.82, '5 m', ha='center', fontsize=7.5)
ax = fig.add_subplot(gs[2, :])
fa = np.array([pairs[k][0] for k in ok])
for name, label in GHOST:
    col = {'D8': BEFORE, 'P1': ORANGE, 'learned': TEAL}[name]
    y = np.array([ov[name][k] for k in ok])
    ax.plot(fa, y, 'o', ms=3.2, color=col, mec='white', mew=0.3,
            label='%s: median %.2f' % (label.split(' (')[0] if name != 'D8' else 'D8', np.median(y)))
for pr in SITES:
    ax.axvline(pr[0], color=AXIS, lw=0.8, ls=':')
ax.set_xlabel('outbound frame of the revisit site')
ax.set_ylabel('overlap of the two passes')
ax.set_ylim(0, 1)
ax.legend(loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
save(fig, 'fig_ghosting.png')

(OUT / 'fig_stats2.json').write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
