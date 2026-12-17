"""Post-run, metric camera footprint. No access from the tracking pipeline."""
from collections import defaultdict

import cv2
import numpy as np

from mot.dataset import iter_frames
from mot.road_grid import RoadGrid
from mot.road_plane import RoadPlane


def warp_ground(image, grid, extent=(0, 80, -35, 35), ppm=12):
    """Return an RGB image with row 0 at the lowest ego y (origin='lower')."""
    x0, x1, y0, y1 = extent
    w, h = round((x1-x0)*ppm), round((y1-y0)*ppm)
    x, y = np.meshgrid(x0+(np.arange(w)+.5)/ppm, y0+(np.arange(h)+.5)/ppm)
    # Avoid projecting behind the camera or into the outer polynomial
    # distortion lobes. Invert the calibration on the two image sides.
    xyz = grid.surface(np.c_[x.ravel(), y.ravel()])
    pc = (xyz-grid.camera) @ grid.R.T
    edges = np.array([[u, v] for u in (0, grid.width) for v in np.linspace(0, grid.height, 25)])
    xmax = abs(cv2.undistortPoints(edges, grid.K, grid.D)[:, 0, 0]).max()+.02
    valid = (pc[:, 2] > .2) & (abs(pc[:, 0]) <= xmax*pc[:, 2]) & (abs(pc[:, 1]) < pc[:, 2])
    uv = np.full((h*w, 2), -2., np.float32)
    uv[valid] = grid.project(xyz[valid])
    remap = cv2.remap(image, uv.reshape(h, w, 2), None, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=(244, 241, 237))
    return cv2.cvtColor(remap, cv2.COLOR_BGR2RGB)


def background(dataset, role, seq, ids, static):
    """Use only images included in the run. Keep a common plot plane across variants."""
    plane = RoadPlane(30, fallback=(121, .985)) if static else None
    middle = ids[len(ids)//2]
    included = set(ids)
    used = []
    ref = None
    for fr in iter_frames(dataset, role, [seq]):
        if fr.id not in included:
            continue
        if fr.id == middle:
            ref = fr
        if plane is not None and fr.index > 0 and plane.info is None and not fr.duplicate:
            plane.push(fr.image_path, fr.calib)
            used.append(fr)
        if ref and (not plane or plane.info is not None):
            break
    if ref is None:
        raise ValueError(f'Missing fan reference frame {middle}')
    n = plane.normal() if plane is not None else None
    normal = n if n is not None else ref.calib.T_cam_ego[:3, 2]
    grid = RoadGrid(ref.calib, normal, 1.77 if static else 1.78)
    if plane is not None and plane.background is not None:
        image = plane.background
        label = 'median road background'
    else:
        image = cv2.imread(str(ref.image_path))
        used = [ref]
        label = f'frame {ref.index} for context'
    source = dict(images={f.id: f.image_sha256 for f in used}, normal=np.asarray(normal).tolist(),
                  clearance_m=float(grid.distance), plane='lane' if n is not None else 'ego')
    return warp_ground(image, grid), label, source


def draw(ax, road, title):
    ax.imshow(road, extent=(0, 80, -35, 35), origin='lower', alpha=.66)
    ax.set(xlim=(0, 80), ylim=(-35, 35), xlabel='Forward x (m)', ylabel='Left y (m)',
           title=title, aspect='equal')
    ax.axvline(35, ls='--', lw=1, color='#8a394b')
    ax.text(35.8, 32, '35 m', color='#8a394b', fontsize=8)
    ax.grid(alpha=.24, color='white')
    ax.spines[['right', 'top']].set_visible(False)


def chart(dataset, role, seq, ids, trk, gt, static):
    import matplotlib.pyplot as plt
    road, label, source = background(dataset, role, seq, ids, static)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), layout='constrained')
    for ax, cls in zip(axes, ['Car', 'Scooter']):
        points = defaultdict(list)
        for r in trk:
            if r['sequence'] == seq and r['cls'] == cls:
                points[r['track_id']].append((float(r['x']), float(r['y'])))
        draw(ax, road, f'{cls}   /   {len(points)} IDs   /   {sum(map(len, points.values()))} outputs')
        if gt:
            targets = [o['xyz'] for fid in ids for o in gt[fid]['targets'] if o['cls'] == cls]
            if targets:
                ax.scatter(*np.asarray(targets)[:, :2].T, s=18, facecolors='none',
                           edgecolors='#ffe14f', linewidths=.9, label='Dev target')
        for j, (_, path) in enumerate(points.items()):
            xy = np.array(path)
            if static:
                ax.plot(*xy.T, lw=1.5, color=plt.cm.tab20(j % 20), alpha=.95)
                ax.scatter(*xy[0], s=13, facecolor='#112f47', edgecolor='white',
                           lw=.5, zorder=4, label='First output' if j == 0 else None)
            else:
                ax.scatter(*xy.T, s=5, color='#074475', alpha=.75, label='Output' if j == 0 else None)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='lower left', fontsize=8)
    mode = 'Static camera tracks' if static else 'Per-frame ego positions, not world paths'
    fig.suptitle(f'{seq}    |    {mode}    •    {label}\n'
                 'Ground-plane projection only. Upright objects stretch in the background.', fontsize=12)
    return fig, source
