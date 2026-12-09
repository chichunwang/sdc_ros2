#!/usr/bin/env python3
"""Pipeline diagram of the final Track2 result (Public 0.152), Midterm01 deck colours -> <out>/fig_pipeline.{png,pdf}.

Drawing only; reads no run data (scores are the reported Public values listed in doc/03).
CJK labels need outputs/cache/slides/fonts/NotoSansCJK-*.ttc (copied from the host's /usr/share/fonts/opentype/noto).

  scripts/dev.sh exec python deliverables/slides_src/make_pipeline_fig.py outputs/cache/slides
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'outputs/cache/slides')
for f in sorted((OUT / 'fonts').glob('NotoSansCJK-*.ttc')):
    fm.fontManager.addfont(str(f))
CJK = fm.FontProperties(fname=str(OUT / 'fonts/NotoSansCJK-Regular.ttc')).get_name()
plt.rcParams.update({'font.sans-serif': [CJK, 'DejaVu Sans'], 'font.family': 'sans-serif'})

NAVY, ORANGE, SLATE, LINE, PALE, OFF = '#192D3C', '#E8892B', '#567286', '#D4E1EA', '#E9F1F6', '#9AABB8'
W, H = 13.333, 7.5   # slide size in inches; axes units = inches

fig = plt.figure(figsize=(W, H), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')


def box(x, y, w, h, fc='white', ec=LINE, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.07', fc=fc, ec=ec, lw=lw))


def stage(x, y, w, h, title, items):
    """Stage box: pale header strip + items; item = (own?, text). Own work gets an orange square, off-the-shelf grey."""
    box(x, y, w, h)
    ax.add_patch(Rectangle((x + 0.01, y + h - 0.44), w - 0.02, 0.43, fc=PALE, ec='none'))
    ax.text(x + 0.14, y + h - 0.225, title, fontsize=13, color=NAVY, weight='bold', va='center')
    cy = y + h - 0.72
    for own, s in items:
        ax.add_patch(Rectangle((x + 0.16, cy - 0.06), 0.12, 0.12, fc=ORANGE if own else OFF, ec='none'))
        ax.text(x + 0.38, cy + 0.085, s, fontsize=10.5, color=NAVY, va='top', linespacing=1.35)
        cy -= 0.22 + 0.24 * (s.count('\n') + 1)


def arrow(x0, y0, x1, y1, color=SLATE, lw=1.6):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=15, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


# title and legend
ax.text(0.45, 7.0, 'Track2 Pipeline（最終 Public 0.152）', fontsize=24, color='black', va='center')
for i, (c, s) in enumerate([(ORANGE, '自己做的'), (OFF, '現成元件')]):
    ax.add_patch(Rectangle((10.3 + i * 1.45, 6.94), 0.16, 0.16, fc=c, ec='none'))
    ax.text(10.53 + i * 1.45, 7.02, s, fontsize=11, color=NAVY, va='center')

# inputs
ax.text(0.32, 6.25, '輸入（官方資料）', fontsize=11, color=SLATE, va='center')
for y, s in [(4.85, '前鏡頭影像\n1440×928，4206 張'), (3.62, 'LoGeR 點雲\n每幀一份、尺度會飄'),
             (2.39, '官方內參\n針孔、沒有畸變')]:
    box(0.3, y, 1.6, 0.98, fc=PALE, ec=PALE)
    ax.text(1.1, y + 0.49, s, fontsize=10.5, color=NAVY, ha='center', va='center', linespacing=1.4)
ax.plot([2.02, 2.02], [2.88, 5.62], color=SLATE, lw=1.6)
for y0, y1 in [(4.36, 4.36), (3.11, 3.11), (5.34, 5.34)]:
    ax.plot([1.9, 2.02], [y0, y1], color=SLATE, lw=1.6)
arrow(2.02, 5.62, 2.25, 5.62)
arrow(2.02, 3.0, 2.25, 3.0)

# (1) gslam band
box(2.25, 5.05, 6.15, 1.38)
ax.add_patch(Rectangle((2.26, 5.99), 6.13, 0.43, fc=PALE, ec='none'))
ax.text(2.39, 6.205, '① gslam（自寫，E21／E27）', fontsize=13, color=NAVY, weight='bold', va='center')
ax.add_patch(Rectangle((2.41, 5.57), 0.12, 0.12, fc=ORANGE, ec='none'))
ax.text(2.63, 5.63, 'SIFT＋GPU GICP 里程計 → 視覺閉環 → pose graph → 相機高度尺度 → BA＋相機自校正',
        fontsize=10.5, color=NAVY, va='center')
ax.text(2.63, 5.27, '交給後面：相機校正 cx, cy, k1, k2、177 對閉環幀對、SIFT 特徵與匹配', fontsize=10, color=SLATE,
        va='center')

# main row
Y, HH = 1.55, 2.95
stage(2.25, Y, 3.05, HH, '② DROID-SLAM（D8）', [
    (True, '影像先去畸變（用 ① 的校正）'),
    (True, 'LoGeR 深度 × 相機高度尺度\n→ RGB-D 深度先驗'),
    (True, '閉環：PnP 量測 → pose graph\n粗修 → 寫回 DROID 細修'),
    (False, 'DROID 光流前端＋全域 BA'),
])
stage(5.7, Y, 2.7, HH, '③ 反向重訪（P1）', [
    (True, '來回兩趟各拼 LoGeR 子圖\nGICP 量兩趟的相對位姿'),
    (True, '只用垂直、橫向、俯仰、側傾'),
    (True, '逐幀 SE(3) pose graph'),
    (False, 'small_gicp、GTSAM'),
])
stage(8.8, Y, 3.1, HH, '④ 全解析度 BA（F1＋learned）', [
    (True, '初值＝③ 的位姿（1440×928）'),
    (True, '觀測：SIFT＋SuperPoint 軌跡'),
    (True, '保留邊：相鄰（鬆）、閉環、反向'),
    (True, '相機內參 cx, cy, k1, k2 一起估'),
    (False, 'SuperPoint＋LightGlue、GTSAM'),
])
box(12.2, 2.35, 0.95, 1.3, fc=PALE, ec=PALE)
ax.text(12.675, 3.25, 'result_2.csv', fontsize=9.5, color=NAVY, ha='center', va='center')
ax.text(12.675, 2.9, 'Public', fontsize=9.5, color=SLATE, ha='center', va='center')
ax.text(12.675, 2.6, '0.152', fontsize=14, color=ORANGE, weight='bold', ha='center', va='center')

arrow(3.75, 5.05, 3.75, Y + HH)
ax.text(3.85, 4.75, '校正、閉環幀對', fontsize=9.5, color=SLATE, va='center')
ax.plot([8.4, 10.35], [5.74, 5.74], color=SLATE, lw=1.6)
arrow(10.35, 5.74, 10.35, Y + HH)
ax.text(8.55, 5.88, 'SIFT 特徵與匹配', fontsize=9.5, color=SLATE, va='center')
for x0, x1, s in [(5.3, 5.7, '位姿'), (8.4, 8.8, '位姿'), (11.9, 12.2, '')]:
    arrow(x0, 3.0, x1, 3.0)
    if s:
        ax.text((x0 + x1) / 2, 3.14, s, fontsize=8.5, color=SLATE, ha='center', va='bottom')

# Public score under each stage
ax.text(0.32, 1.0, 'Track2 Public\n（baseline 0.658）', fontsize=10, color=SLATE, va='center', linespacing=1.35)
steps = [(2.25, 3.05, [('原樣 D1', '25.065'), ('去畸變', '3.318'), ('高度尺度', '2.481'), ('閉環', '1.466')]),
         (5.7, 2.7, [('反向重訪', '0.457')]),
         (8.8, 3.1, [('全解析度 BA', '0.254'), ('＋SuperPoint', '0.152')])]
prev = None
for x, w, items in steps:
    for k, (lab, val) in enumerate(items):
        cx = x + w * (k + 0.5) / len(items)
        last = val == '0.152'
        ax.text(cx, 1.17, lab, fontsize=9, color=SLATE, ha='center', va='center')
        ax.text(cx, 0.86, val, fontsize=14 if last else 12.5, color=ORANGE if last else NAVY, ha='center',
                va='center', weight='bold' if last else 'normal')
        if prev is not None:
            ax.text((prev + cx) / 2, 0.86, '→', fontsize=11, color=OFF, ha='center', va='center')
        prev = cx

ax.text(0.32, 0.3, 'Track1：① gslam（E21）估出畸變 → DROID 用去畸變影像（D2）→ Public 0.068；'
        '第二份是全自寫的 gslam＋BA（0.085）。', fontsize=10.5, color=SLATE, va='center')

for ext in ('png', 'pdf'):
    fig.savefig(OUT / ('fig_pipeline.' + ext), facecolor='white')
print('wrote', OUT / 'fig_pipeline.png')
