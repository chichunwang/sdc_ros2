#!/usr/bin/env python3
"""Method diagrams for the Midterm02 report (Chinese labels; no data). Style follows the Midterm01 report figures:
grey = input / output, light green = off-the-shelf system with our changes, light blue = our own code.

The Traditional-Chinese face of Noto Serif CJK is extracted to outputs/cache/report_fonts/NotoSerifCJKtc-*.otf
(fontTools; the .ttc's first face is JP and puts the full-width comma in the JP position). On the host:
  python -c "from fontTools.ttLib import TTCollection as C
  [f.save('outputs/cache/report_fonts/NotoSerifCJKtc-%s.otf' % w) for w in ('Regular', 'Bold')
   for f in C('/usr/share/fonts/opentype/noto/NotoSerifCJK-%s.ttc' % w).fonts if f['name'].getDebugName(1).endswith('TC')]"

  sg docker -c "docker run --rm -u $(id -u):$(id -g) -e MPLCONFIGDIR=/tmp -v $PWD:/work midterm02_report:lo \
      python3 deliverables/report_src/make_report_diagrams.py outputs/cache/report_figs"
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'outputs/cache/report_figs')
OUT.mkdir(parents=True, exist_ok=True)
for f in Path('outputs/cache/report_fonts').glob('NotoSerifCJKtc-*.otf'):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({'font.family': 'Noto Serif CJK TC', 'font.size': 9})
FILL = dict(io=('#F1F3F5', '#C9D2D9'), ext=('#EAF3EC', '#B9D3BF'), own=('#E7EEF8', '#B7C9E2'))
TITLE, BODY, ARROW = '#25333F', '#6C7E8C', '#6E8391'
LH = 0.031   # line height (axis units = figure widths)


def bh(n):
    """Box height for n body lines."""
    return 0.062 + n * LH


def box(ax, x, ytop, w, title, lines, kind='own', h=None):
    h = h or bh(len(lines))
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, ytop - h), w, h, boxstyle='round,pad=0.0,rounding_size=0.01', fc=fc, ec=ec,
                                lw=0.9))
    ax.text(x + 0.011, ytop - 0.014, title, ha='left', va='top', fontsize=9.2, color=TITLE, weight='bold')
    for i, t in enumerate(lines):
        ax.text(x + 0.011, ytop - 0.052 - i * LH, t, ha='left', va='top', fontsize=7.6, color=BODY)
    return ytop - h


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=9, color=ARROW, lw=0.9, shrinkA=0,
                                 shrinkB=0))


def poly(ax, pts):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=ARROW, lw=0.9, solid_capstyle='butt')
    arrow(ax, pts[-2], pts[-1])


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, h / w)
    ax.axis('off')
    return fig, ax, h / w


def legend(ax, y):
    for i, (k, t) in enumerate((('io', '輸入／輸出'), ('ext', '現成系統＋我的改動'), ('own', '自寫程式'))):
        ax.add_patch(Rectangle((0.25 + i * 0.2, y), 0.022, 0.02, fc=FILL[k][0], ec=FILL[k][1]))
        ax.text(0.28 + i * 0.2, y + 0.01, t, va='center', fontsize=8, color=BODY)


# ------------------------------------------------------------------ 1. whole pipeline (Track1 and Track2)
fig, ax, H = canvas(7.2, 4.55)
top = H - 0.06
y1 = box(ax, 0.01, top, 0.18, '前鏡頭影像', ['1440×928、10 Hz', '檔名＝整數奈秒時間戳'], 'io')
y2 = box(ax, 0.01, y1 - 0.025, 0.18, 'LoGeR 點雲', ['每幀一份、相機座標', '尺度約為公尺、含天空'], 'io')
y3 = box(ax, 0.01, y2 - 0.025, 0.18, '內參與 IMU', ['官方針孔內參', 'IMU 只有 Track1', '只當獨立裁判'], 'io')
ax.text(0.235, H - 0.022, '共同的自寫前段', fontsize=9.5, color=TITLE, weight='bold', va='top')
g_bot = box(ax, 0.235, top, 0.25, '① gslam（自寫）',
            ['SIFT＋GPU GICP 里程計', '視覺閉環＋點雲驗證', 'pose graph、相機高度尺度',
             'BA＋相機自校正（Cal3DS2）', '交出：cx, cy, k1, k2、', '閉環幀對、SIFT 軌跡'], 'own')
ax.text(0.53, H - 0.022, 'Track1（1314 幀、三圈）', fontsize=9.5, color=TITLE, weight='bold', va='top')
box(ax, 0.53, top, 0.22, '② DROID-SLAM D2', ['影像先用 ① 的畸變校正', '官方權重、預設參數'], 'ext')
box(ax, 0.79, top, 0.20, 'result_1.csv', ['1314 列 camera-to-world', 'Public 0.068', 'Private 0.063（選定）'], 'io')
t2y = g_bot - 0.05
ax.text(0.27, t2y + 0.028, 'Track2（4206 幀、約 2.1 km、無 IMU）', fontsize=9.5, color=TITLE, weight='bold', va='top')
lines8 = ['影像用 ① 的畸變校正', '相機高度校正的 LoGeR 深度', '當 RGB-D 弱先驗', '閉環：PnP 量測 → SE(3) 粗修',
          '→ 寫回 DROID 全域 BA 細修']
hb = bh(len(lines8))
box(ax, 0.235, t2y, 0.25, '② DROID-SLAM D8', lines8, 'ext')
box(ax, 0.51, t2y, 0.225, '③ 反向重訪約束 P1', ['同一條路來回各一次', '兩趟各拼 45 幀 LoGeR 子圖', 'GICP 量相對位姿',
                                          '只用垂直、橫向、俯仰、側傾', '逐幀 SE(3) pose graph'], 'own')
box(ax, 0.76, t2y, 0.23, '④ 全解析度 BA', ['初值＝③ 的位姿', 'SIFT＋SuperPoint／LightGlue', '同向閉環、反向約束保留',
                                       '內參 cx, cy, k1, k2 一起估', '→ result_2.csv（選定）'], 'own')
xm = 0.212
for yy in (top - bh(2) / 2, y1 - 0.025 - bh(2) / 2, y2 - 0.025 - bh(3) / 2):
    ax.plot([0.19, xm], [yy, yy], color=ARROW, lw=0.9)
ax.plot([xm, xm], [top - bh(2) / 2, y2 - 0.025 - bh(3) / 2], color=ARROW, lw=0.9)
arrow(ax, (xm, top - 0.09), (0.235, top - 0.09))
arrow(ax, (0.485, top - 0.07), (0.53, top - 0.07))
arrow(ax, (0.75, top - 0.07), (0.79, top - 0.07))
arrow(ax, (0.252, g_bot), (0.252, t2y))
arrow(ax, (0.485, t2y - hb / 2), (0.51, t2y - hb / 2))
arrow(ax, (0.735, t2y - hb / 2), (0.76, t2y - hb / 2))
poly(ax, [(0.485, g_bot + 0.03), (0.875, g_bot + 0.03), (0.875, t2y)])
ax.text(0.62, g_bot + 0.036, 'SIFT 軌跡與閉環幀對也交給 ④', fontsize=7.6, color=BODY, ha='center', va='bottom')
legend(ax, 0.012)
fig.savefig(OUT / 'dia_pipeline.png', dpi=220, facecolor='white')
plt.close(fig)

# ------------------------------------------------------------------ 2. gslam per frame (front end and back end)
fig, ax, H = canvas(7.2, 4.3)
top = H - 0.02
a = box(ax, 0.01, top, 0.18, 'LoGeR 點雲', ['相機座標、OpenCV 軸', '315×196 規則格點'], 'io')
box(ax, 0.01, a - 0.05, 0.18, '前鏡頭影像', ['依 timestamp 排序', 'RootSIFT 特徵'], 'io')
box(ax, 0.22, top, 0.20, 'GPU 前處理', ['深度範圍、體素降採樣', '孤立點過濾（CuPy）'], 'own')
box(ax, 0.22, a - 0.05, 0.20, '視覺初值', ['GPU 描述子比對', 'Essential 或 PnP'], 'own')
g = box(ax, 0.455, top, 0.255, 'GPU 配準與品質閘門',
        ['GICP／point-to-plane ICP', '對局部子圖、Cauchy 權重', '對應距離 1.0 m → 0.4 m', '視覺位姿同時當先驗',
         '閘門：fitness、RMSE、退化、', '旋轉與影像一致', '失敗：換初值重試或沿用預測'], 'own')
k = box(ax, 0.745, top, 0.245, 'keyframe 與閉環',
        ['約每 1 m 一個 keyframe', '更新局部子圖', 'GPU 描述子投票找候選', 'Essential／PnP 影像驗證', '點雲配準驗證',
         '密集跨圈閉環'], 'own', h=top - g)
ytop2 = g - 0.06
p = box(ax, 0.22, ytop2, 0.34, 'pose graph（GTSAM）', ['里程計邊沿行進方向放寬、閉環 Huber', '相機高度尺度圖修正每幀長度'], 'own')
box(ax, 0.595, ytop2, 0.395, 'BA＋相機自校正（GTSAM LM）', ['重投影誤差＋鬆的相鄰邊；剔除 > 4 px 後再解',
                                                       '第 2、3 輪放開 cx, cy, k1, k2'], 'own')
arrow(ax, (0.19, top - bh(2) / 2), (0.22, top - bh(2) / 2))
arrow(ax, (0.19, a - 0.05 - bh(2) / 2), (0.22, a - 0.05 - bh(2) / 2))
poly(ax, [(0.42, top - bh(2) / 2), (0.437, top - bh(2) / 2), (0.437, top - 0.10), (0.455, top - 0.10)])
poly(ax, [(0.42, a - 0.05 - bh(2) / 2), (0.437, a - 0.05 - bh(2) / 2), (0.437, top - 0.20), (0.455, top - 0.20)])
arrow(ax, (0.71, top - 0.15), (0.745, top - 0.15))
poly(ax, [(0.8675, k), (0.8675, g - 0.03), (0.39, g - 0.03), (0.39, ytop2)])
arrow(ax, (0.56, ytop2 - bh(2) / 2), (0.595, ytop2 - bh(2) / 2))
ax.text(0.5, p - 0.035, '非 keyframe 的 pose 由前後 keyframe 的修正在 SE(3) 上內插；每張影像都輸出一列。',
        fontsize=8, color=BODY, ha='center')
fig.savefig(OUT / 'dia_gslam.png', dpi=220, facecolor='white')
plt.close(fig)

# ------------------------------------------------------------------ 3. why only some components of an opposite pass are trusted
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
for ax in axs:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis('off')
ax = axs[0]
ax.add_patch(Rectangle((0.3, 0.9), 9.4, 1.5, fc='#EEF2F5', ec='#C9D2D9'))
ax.text(5, 4.55, '去程與回程看同一點，視線方向相反', ha='center', va='top', fontsize=9.5, color=TITLE, weight='bold')
for cx, d, col, lab in ((1.6, 1, '#2A7F96', '去程相機'), (8.4, -1, '#C8862E', '回程相機')):
    ax.add_patch(Polygon([[cx - 0.35 * d, 1.4], [cx - 0.35 * d, 1.9], [cx + 0.35 * d, 1.65]], fc=col, ec='none'))
    ax.text(cx, 1.05, lab, ha='center', fontsize=8, color=col)
    ax.plot([cx + 0.4 * d, 5 - 0.1 * d], [1.7, 3.1], color=col, lw=0.9, ls='--')
ax.plot(5, 3.2, 'o', color=TITLE, ms=6)
ax.text(5, 3.45, '路邊的同一點', ha='center', fontsize=8, color=TITLE)
ax.text(5, 1.6, '道路', ha='center', fontsize=8, color=BODY)
ax.text(5, 0.35, 'LoGeR 深度比例有誤差 → 點沿各自的視線被推遠', ha='center', fontsize=8.5, color=BODY)
ax = axs[1]
ax.text(5, 4.55, '相減後：橫向抵消、沿線加倍', ha='center', va='top', fontsize=9.5, color=TITLE, weight='bold')
P0 = (5, 1.7)
ax.plot(*P0, 'o', color=TITLE, ms=6)
ax.add_patch(FancyArrowPatch(P0, (7.0, 2.9), arrowstyle='-|>', mutation_scale=10, color='#2A7F96', lw=1.5))
ax.add_patch(FancyArrowPatch(P0, (3.0, 2.9), arrowstyle='-|>', mutation_scale=10, color='#C8862E', lw=1.5))
ax.text(7.1, 2.95, '去程看到的偏移', fontsize=8, color='#2A7F96', va='bottom')
ax.text(2.9, 2.95, '回程看到的偏移', fontsize=8, color='#C8862E', va='bottom', ha='right')
ax.plot([5, 5], [1.7, 2.9], color='#8A99A6', lw=1.0, ls=':')
ax.plot([3.0, 7.0], [2.9, 2.9], color='#8A99A6', lw=0.6, ls=':')
ax.add_patch(FancyArrowPatch((3.0, 3.35), (7.0, 3.35), arrowstyle='<|-|>', mutation_scale=9, color='#9C5A8C', lw=1.3))
ax.text(5, 3.5, '沿線分量相反 → 兩趟差值加倍（實測同號偏 1.4–2 m）', ha='center', fontsize=7.8, color='#9C5A8C')
ax.text(5, 1.2, '橫向分量相同 → 相減抵消（垂直同理）', fontsize=7.8, color='#2F3B45', ha='center')
ax.text(5, 0.35, '所以只約束垂直、橫向、俯仰、側傾；沿線與航向給極大的 σ', ha='center', fontsize=8.5, color=BODY)
fig.tight_layout()
fig.savefig(OUT / 'dia_opposite.png', dpi=220, facecolor='white')
plt.close(fig)
print('ok')
