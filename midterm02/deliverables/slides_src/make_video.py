#!/usr/bin/env python3
"""Frames of the Track2 reconstruction video (read-only on runs; no GT) -> <out>/video/f_0000.jpg ...

Left: front camera image; right: top view, the final trajectory (Public 0.152) drawn up to the current frame over
D2 (Public 3.318, grey dashed), both in metres by route length, D2 Sim(3)-aligned to the final.
The container has no H.264 encoder, so encoding runs on the host (bundled ffmpeg of imageio-ffmpeg):

  scripts/dev.sh exec python deliverables/slides_src/make_video.py outputs/cache/slides
  ffmpeg -y -framerate 30 -i outputs/cache/slides/video/f_%04d.jpg -c:v libx264 -pix_fmt yuv420p -crf 25 -preset slow \
         -movflags +faststart deliverables/slides_assets/track2_video.mp4
"""
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'vslam'))
from lap_consistency import umeyama  # noqa: E402
from gslam.dataset import Dataset  # noqa: E402

OUT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'outputs/cache/slides')
VID = OUT / 'video'
shutil.rmtree(VID, ignore_errors=True)
VID.mkdir(parents=True)
RUN = ROOT / 'outputs/run'
STEP, W, H = 6, 1280, 720
NAVY, BEFORE, ORANGE_BGR, NAVY_BGR, SLATE_BGR = '#192D3C', '#9AABB8', (43, 137, 232), (60, 45, 25), (134, 114, 86)


def load(run):
    rows = list(csv.reader(open(RUN / run / 'result_2.csv')))[1:]
    return np.array([[float(x) for x in q[1:]] for q in rows]).reshape(-1, 4, 4)


def metric(X):
    return X * 2100.0 / np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1))


Tf = load('track02_full_2611190611')
F = metric(Tf[:, :3, 3])
X2 = metric(load('track02_full_2611171900')[:, :3, 3])
s, R, t = umeyama(X2, F)
D2 = s * X2 @ R.T + t
nrm = np.load(ROOT / 'outputs/cache/dev53_normals.npy')
ok = np.all(np.isfinite(nrm[:, 1:]), 1)
up = np.einsum('nij,nj->ni', Tf[nrm[ok, 0].astype(int), :3, :3], nrm[ok, 1:]).mean(0)
up /= np.linalg.norm(up)
h1 = np.cross(up, [1.0, 0, 0])
h1 /= np.linalg.norm(h1)
h2 = np.cross(up, h1)
P = lambda X: np.c_[(X - F[0]) @ h1, (X - F[0]) @ h2]  # noqa: E731
pf, pd = P(F), P(D2)

# static background of the top view, rendered once; data -> pixel mapping taken from the axes transform
fig = plt.figure(figsize=(6.4, 7.2), dpi=100)
ax = fig.add_axes([0.08, 0.06, 0.88, 0.86])
ax.plot(pd[:, 0], pd[:, 1], color=BEFORE, lw=1.4, ls='--')
ax.plot(pf[:, 0], pf[:, 1], color='#E6ECF0', lw=5, solid_capstyle='round')
ax.set_aspect('equal')
ax.tick_params(colors='#567286', labelsize=8)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.grid(color='#D4E1EA', lw=0.6)
ax.set_xlabel('m', color='#567286')
fig.canvas.draw()
bg = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(), cv2.COLOR_RGB2BGR)
pix = ax.transData.transform(pf)
pix[:, 1] = bg.shape[0] - pix[:, 1]
pix = np.round(pix).astype(np.int32)
plt.close(fig)

ds = Dataset(str(ROOT / 'data/data_VSLAM-T2/Track2/data'))
frames = list(range(0, len(F), STEP)) + [len(F) - 1]
for k, i in enumerate(frames):
    canvas = np.full((H, W, 3), 255, np.uint8)
    cam = cv2.resize(ds.load_image(i), (640, 412), interpolation=cv2.INTER_AREA)
    canvas[140:552, 0:640] = cam
    cv2.putText(canvas, 'Track2 front camera', (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, NAVY_BGR, 2, cv2.LINE_AA)
    cv2.putText(canvas, 'frame %4d / %d' % (i, len(F)), (16, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.9, SLATE_BGR, 2, cv2.LINE_AA)
    cv2.line(canvas, (16, 600), (60, 600), ORANGE_BGR, 4, cv2.LINE_AA)
    cv2.putText(canvas, 'final trajectory  (Public 0.152)', (72, 607), cv2.FONT_HERSHEY_SIMPLEX, 0.7, NAVY_BGR, 2,
                cv2.LINE_AA)
    for xx in range(16, 60, 10):
        cv2.line(canvas, (xx, 645), (xx + 5, 645), (184, 171, 154), 2, cv2.LINE_AA)
    cv2.putText(canvas, 'D2 before  (Public 3.318)', (72, 652), cv2.FONT_HERSHEY_SIMPLEX, 0.7, NAVY_BGR, 2, cv2.LINE_AA)
    right = bg.copy()
    cv2.polylines(right, [pix[:i + 1].reshape(-1, 1, 2)], False, ORANGE_BGR, 3, cv2.LINE_AA)
    cv2.circle(right, tuple(int(c) for c in pix[i]), 9, NAVY_BGR, -1, cv2.LINE_AA)
    cv2.circle(right, tuple(int(c) for c in pix[i]), 9, (255, 255, 255), 2, cv2.LINE_AA)
    canvas[:, 640:] = right
    cv2.imwrite(str(VID / ('f_%04d.jpg' % k)), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if i == frames[int(len(frames) * 0.62)]:
        cv2.imwrite(str(OUT / 'track2_video_cover.png'), canvas)
print('frames', len(frames), 'cover', OUT / 'track2_video_cover.png')
