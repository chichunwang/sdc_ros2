#!/usr/bin/env python3
"""Comparison video: how the Track2 trajectory changes with each method step (read-only on runs; no GT).

Every version is scaled to a 2.1 km route and Sim(3)-aligned to the final version, then the video morphs from one
version to the next. Left: top view (orange = current version, grey dashed = previous step) with a zoom on the
start / end, and below it where this step moved the trajectory (distance to the previous step along the route,
opposite-revisit sections shaded); right: Public score of each step and the start-end distance (the car really returns to the start,
so it should be ~0; needs no GT). compare_stats.json also keeps the opposite-revisit height difference, which is not
shown: it is a local two-pass metric and does not rank the versions like the score does.

  scripts/dev.sh exec python deliverables/slides_src/make_compare_video.py outputs/cache/slides
  ffmpeg -y -framerate 30 -i outputs/cache/slides/compare/f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 22 \
         -preset slow -movflags +faststart deliverables/slides_assets/track2_compare.mp4
CJK labels need outputs/cache/slides/fonts/NotoSansCJK-*.ttc (copied from the host's /usr/share/fonts/opentype/noto).
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from lap_consistency import umeyama  # noqa: E402

OUT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'outputs/cache/slides')
FR = OUT / 'compare'
shutil.rmtree(FR, ignore_errors=True)
FR.mkdir(parents=True)
for f in sorted((OUT / 'fonts').glob('NotoSansCJK-*.ttc')):
    fm.fontManager.addfont(str(f))
CJK = fm.FontProperties(fname=str(OUT / 'fonts/NotoSansCJK-Regular.ttc')).get_name()
plt.rcParams.update({'font.sans-serif': [CJK, 'DejaVu Sans'], 'font.family': 'sans-serif', 'axes.unicode_minus': False})
NAVY, SLATE, GHOST, ORANGE, GRID = '#192D3C', '#567286', '#9AABB8', '#E8892B', '#D4E1EA'
RUN = ROOT / 'outputs/run'
STEPS = [  # run, short label, what changed, Public (user-reported, test_info.json)
    ('track02_full_2611171743', 'D1', 'DROID-SLAM 原樣（官方針孔內參）', 25.065),
    ('track02_full_2611171900', 'D2', '＋相機自校正（去畸變）', 3.318),
    ('track02_full_2611171938', 'D6', '＋相機高度校正 LoGeR 尺度', 2.481),
    ('track02_full_2611172006', 'D8', '＋先粗後細閉環', 1.466),
    ('track02_full_2611172340', 'P1', '＋反向重訪約束（只用橫向、垂直）', 0.457),
    ('track02_full_2611172344', 'F1', '＋全解析度 SIFT BA', 0.254),
    ('track02_full_2611200139', 'F1＋weak', '＋停車、起步處補里程計邊', 0.242),
    ('track02_full_2611190611', 'F1＋learned', '＋SuperPoint／LightGlue 特徵', 0.152),
]
HOLD, MORPH, FPS = 48, 33, 30
NOTE = [  # one line on what the step does (doc/03, doc/06)
    'DROID 原樣：單目尺度沿路線漂移，\n形狀完全錯',
    '去畸變後形狀出來了，\n但頭尾還差 33 m',
    'LoGeR 深度先用相機高度校正，\n再當 DROID 的弱先驗',
    'PnP pose graph 先把頭尾拉近，\n再交給 DROID 細修',
    '同一條路來回兩趟用點雲對齊，\n只用橫向與垂直（灰底路段）',
    '以 P1 為初值，\n全解析度 SIFT BA 細修',
    '停車、起步處用 DROID 里程計邊\n接上斷點',
    '加入 SuperPoint／LightGlue，\n跨圈觀測變 5 倍',
]


def load(run):
    rows = list(csv.reader(open(RUN / run / 'result_2.csv')))[1:]
    return np.array([[float(x) for x in q[1:]] for q in rows]).reshape(-1, 4, 4)


def metric(X):
    return X * 2100.0 / np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1))


Tf = load(STEPS[-1][0])
F = metric(Tf[:, :3, 3])
nrm = np.load(ROOT / 'outputs/cache/dev53_normals.npy')
ok = np.all(np.isfinite(nrm[:, 1:]), 1)
up = np.einsum('nij,nj->ni', Tf[nrm[ok, 0].astype(int), :3, :3], nrm[ok, 1:]).mean(0)
up /= np.linalg.norm(up)
h1 = np.cross(up, [1.0, 0, 0])
h1 /= np.linalg.norm(h1)
h2 = np.cross(up, h1)
opp = np.load(RUN / 'track02_full_2611172340/debug/edges.npz')['opp_ij'].astype(int)

V, V3, info = [], [], []
for run, lab, what, pub in STEPS:
    X = metric(load(run)[:, :3, 3])
    s, R, t = umeyama(X, F)
    Xa = s * X @ R.T + t
    V.append(np.c_[(Xa - F[0]) @ h1, (Xa - F[0]) @ h2])
    V3.append(Xa)
    gap = float(np.linalg.norm(X[0] - X[-1]))
    dz = float(np.median(np.abs((Xa[opp[:, 0]] - Xa[opp[:, 1]]) @ up)))
    info.append(dict(label=lab, public=pub, start_end_m=round(gap, 2), opposite_dz_median_m=round(dz, 3)))
print(json.dumps(info, indent=1, ensure_ascii=False))
(OUT / 'compare_stats.json').write_text(json.dumps(info, indent=1, ensure_ascii=False))

# ---------- figure with persistent artists ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor='white')
fig.text(0.03, 0.935, 'Track2 軌跡演進：每一步只改一件事', fontsize=24, color='black')
t_step = fig.text(0.03, 0.875, '', fontsize=19, color=NAVY, weight='bold')
fig.text(0.03, 0.02, '各版本以 Sim(3) 對齊到最終版本、路長縮放成 2.1 km（沒有 IMU，公尺為近似）；橘線＝目前版本，灰色虛線＝上一步',
         fontsize=10, color=SLATE)
ax = fig.add_axes([0.03, 0.31, 0.60, 0.54])
ax.set_xlim(-45, 455)
ax.set_ylim(-45, 245)
ax.set_aspect('equal')
ax.grid(color=GRID, lw=0.6)
ax.tick_params(colors=SLATE, labelsize=9)
for sp in ax.spines.values():
    sp.set_visible(False)
ghost, = ax.plot([], [], color=GHOST, lw=1.4, ls='--')
cur, = ax.plot([], [], color=ORANGE, lw=2.4)
st, = ax.plot([], [], 'o', color='white', mec=NAVY, mew=2, ms=10, zorder=5)
en, = ax.plot([], [], 's', color=ORANGE, mec=NAVY, mew=2, ms=9, zorder=5)
ins = ax.inset_axes([0.05, 0.40, 0.40, 0.57])
ins.set_xlim(-40, 45)
ins.set_ylim(-35, 40)
ins.set_aspect('equal')
ins.set_xticks([])
ins.set_yticks([])
ins.set_facecolor('#F7F9FA')
for sp in ins.spines.values():
    sp.set_color(GRID)
ins.set_title('起點 ○／終點 □ 放大', fontsize=11, color=NAVY)
ig, = ins.plot([], [], color=GHOST, lw=1.4, ls='--')
ic, = ins.plot([], [], color=ORANGE, lw=2.4)
ist, = ins.plot([], [], 'o', color='white', mec=NAVY, mew=2, ms=11, zorder=5)
ien, = ins.plot([], [], 's', color=ORANGE, mec=NAVY, mew=2, ms=10, zorder=5)
ax.indicate_inset_zoom(ins, edgecolor=SLATE, alpha=0.6)
# strip: where this step moved the trajectory (distance to the previous step, both aligned to the final)
sx = fig.add_axes([0.07, 0.10, 0.55, 0.15])
DIF = [None] + [np.linalg.norm(V3[i] - V3[i - 1], axis=1) for i in range(1, len(V3))]
cover = np.zeros(len(F), bool)
for a_, b_ in opp:
    cover[max(0, a_ - 12):a_ + 13] = True
    cover[max(0, b_ - 12):b_ + 13] = True
fidx = np.arange(len(F))


def strip(step):
    sx.cla()
    sx.fill_between(fidx, 0, 1, where=cover, transform=sx.get_xaxis_transform(), color='#EEF1F3', lw=0)
    sx.set_xlim(0, len(F) - 1)
    for sp in ('top', 'right'):
        sx.spines[sp].set_visible(False)
    sx.tick_params(colors=SLATE, labelsize=9)
    sx.set_xlabel('frame（灰底＝同一條路來回的反向重訪路段）', fontsize=10, color=SLATE)
    if DIF[step] is None:
        sx.set_ylim(0, 1)
        sx.set_yticks([])
        sx.text(0.5, 0.5, '和上一步的位置差（第一個版本，沒有上一步）', transform=sx.transAxes, ha='center', va='center',
                fontsize=11, color=SLATE)
        return
    d = DIF[step]
    sx.fill_between(fidx, 0, d, color=ORANGE, lw=0, alpha=0.9)
    sx.set_ylim(0, np.percentile(d, 99.5) * 1.15 + 1e-6)
    sx.set_ylabel('m', fontsize=10, color=SLATE)
    sx.set_title('和上一步的位置差：中位數 %.2f m，最大 %.2f m' % (np.median(d), d.max()), fontsize=11, color=NAVY,
                 loc='left')

bx = fig.add_axes([0.80, 0.36, 0.17, 0.50])
labels = [s[1] for s in STEPS]
y = np.arange(len(STEPS))
bars = bx.barh(y, [s[3] - 0.1 for s in STEPS], left=0.1, color=GHOST, height=0.62)
bx.set_xscale('log')
bx.set_xlim(0.1, 60)
bx.set_yticks(y)
bx.set_yticklabels(labels, fontsize=12, color=NAVY)
bx.invert_yaxis()
bx.axvline(0.658, color=SLATE, lw=1, ls=':')
bx.tick_params(axis='x', colors=SLATE, labelsize=9)
bx.set_xticks([0.1, 1, 10])
bx.set_xticklabels(['0.1', '1', '10'])
for sp in ('top', 'right'):
    bx.spines[sp].set_visible(False)
bx.set_title('Track2 Public ATE\n虛線＝baseline 0.658', fontsize=12, color=NAVY, loc='left')
vals = [bx.text(s[3] * 1.12, i, '%.3f' % s[3], va='center', fontsize=11, color=NAVY) for i, s in enumerate(STEPS)]
t_gap = fig.text(0.66, 0.20, '', fontsize=17, color=NAVY, weight='bold')
t_note = fig.text(0.66, 0.07, '', fontsize=14, color=NAVY, linespacing=1.5)
fig.text(0.66, 0.27, '頭尾距離（車子真的回到起點，應接近 0；不需要 GT）', fontsize=11, color=SLATE)


def ease(a):
    return a * a * (3 - 2 * a)


def draw(k, prev, P, step):
    t_step.set_text('%s  %s    Public %.3f' % (STEPS[step][1], STEPS[step][2], STEPS[step][3]))
    for line, data in ((ghost, prev), (ig, prev), (cur, P), (ic, P)):
        line.set_data(*(data.T if data is not None else ([], [])))
    for m_, idx in ((st, 0), (ist, 0), (en, -1), (ien, -1)):
        m_.set_data([P[idx, 0]], [P[idx, 1]])
    for i, b in enumerate(bars):
        b.set_color(ORANGE if i == step else (NAVY if i < step else '#EEF1F3'))
        vals[i].set_alpha(1.0 if i <= step else 0.0)
    t_gap.set_text('頭尾距離  %.1f m' % info[step]['start_end_m'])
    t_note.set_text(NOTE[step])
    if k == 0 or step != draw.last:
        strip(step)
        draw.last = step
    fig.savefig(FR / ('f_%04d.png' % k), dpi=100, facecolor='white')


draw.last = -1
k = 0
for step in range(len(STEPS)):
    prev = V[step - 1] if step else None
    if step:
        for j in range(MORPH):
            a = ease((j + 1) / MORPH)
            draw(k, prev, (1 - a) * V[step - 1] + a * V[step], step)
            k += 1
    for j in range(HOLD + (HOLD if step == len(STEPS) - 1 else 0)):
        draw(k, prev, V[step], step)
        k += 1
        if step == len(STEPS) - 1 and j == 0:
            fig.savefig(OUT / 'track2_compare_cover.png', dpi=100, facecolor='white')
print('frames', k, 'seconds %.1f' % (k / FPS))
