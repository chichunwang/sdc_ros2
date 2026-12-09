#!/usr/bin/env python3
"""Interactive web viewer for a gsplat_scene.py run (viser): fly through the reconstructed scene in a browser.

  docker/viewer.sh outputs/run/<run>            # in midterm02/gaussian_splatting/, then open http://localhost:8080
  mouse: left-drag orbit, right-drag pan, wheel zoom; WASD/QE also move. GUI: jump to a frame of the drive,
  render resolution, show the driven trajectory.

The trajectory is the camera path of the poses the scene was trained with (camera centres, ~1.1-1.3 m above the
road), coloured by time: blue = first frame -> red = last frame. It is only drawn for orientation; it does not change
the scene. The splat render is sent with its depth (viser depth compositing), so the line disappears behind trees,
walls and hedges like a real object instead of being painted over them (before 2026-11-28 it was always on top,
which made it look misplaced where the car drove under a tree crown). viser's depth encoding stops at ~167 m, so
when the camera is far from the route the line is drawn on top again.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsplat_scene as G  # noqa: E402
ROOT = G.GS_ROOT


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--port', type=int, default=8080)
    a = ap.parse_args()
    import viser
    run = Path(a.run)
    run = run if run.is_absolute() else ROOT / run
    ti = json.load(open(run / 'test_info.json'))
    prm = ti['parameters']
    dev = torch.device('cuda')
    ck = torch.load(run / 'ckpt.pt', map_location=dev)
    splats = ck['splats']
    sh = ck['params']['sh_degree']
    _, c2w = G.read_result(G.resolve(prm['track']['poses']))
    sel = prm['params'].get('frames') or (list(range(*prm['params']['segment'])) if prm['params'].get('segment') else None)
    if sel:                                        # block / segment runs train only these global frames
        c2w = c2w[sel]
    c2w[:, :3, 3] *= prm['pose_scale_to_metres']
    up = -c2w[:, :3, 1].mean(0)                     # camera y points down
    up /= np.linalg.norm(up)
    n = len(c2w)
    print(f'{len(splats["means"]):,} Gaussians, {n} frames; open http://localhost:{a.port}', flush=True)

    server = viser.ViserServer(host='0.0.0.0', port=a.port)
    server.scene.set_up_direction(tuple(up))
    P = c2w[:, :3, 3]
    hcam = None
    for key in ('aerial_prune', 'source_aerial_prune'):
        if key in ti and 'camera_height_m' in ti[key]:
            hcam = float(ti[key]['camera_height_m'])
    t = np.linspace(0, 1, n - 1)[:, None]
    seg_col = np.repeat((np.concatenate([t, 0.3 + 0 * t, 1 - t], 1) * 255).astype(np.uint8)[:, None], 2, 1)

    def add_traj(on_road):
        Q = P - (hcam - 0.2) * up if on_road and hcam else P       # on the road: 0.2 m above it, to stay visible
        return server.scene.add_line_segments('/trajectory', np.stack([Q[:-1], Q[1:]], 1), seg_col,
                                              thickness=3.0, thickness_units='screen')

    traj = {'h': add_traj(False)}
    gui_frame = server.gui.add_slider('frame', min=0, max=n - 1, step=1, initial_value=0)
    gui_go = server.gui.add_button('go to frame (driver view)')
    gui_res = server.gui.add_slider('render width [px]', min=320, max=1920, step=32, initial_value=1024)
    gui_traj = server.gui.add_checkbox('show trajectory', initial_value=True)
    gui_road = server.gui.add_checkbox('trajectory on the road (not at camera height)', initial_value=False,
                                       disabled=hcam is None)
    gui_depth = server.gui.add_checkbox('hide trajectory behind the scene', initial_value=True)
    gui_info = server.gui.add_markdown('')

    def goto(client, i):
        R, t = c2w[i, :3, :3], c2w[i, :3, 3]
        with client.atomic():
            client.camera.up_direction = tuple(up)
            client.camera.position = tuple(t)
            client.camera.look_at = tuple(t + R[:, 2] * 5.0)
            client.camera.fov = 2 * np.arctan(prm['image_size'][1] / 2 / prm['calibration']['fy'])

    @gui_go.on_click
    def _(event):
        goto(event.client, int(gui_frame.value))

    @gui_traj.on_update
    def _(_):
        traj['h'].visible = gui_traj.value

    @gui_road.on_update
    def _(_):
        traj['h'].remove()
        traj['h'] = add_traj(gui_road.value)
        traj['h'].visible = gui_traj.value

    @server.on_client_connect
    def _(client):
        goto(client, 0)

    last = {}
    lock = threading.Lock()
    while True:
        for cid, client in list(server.get_clients().items()):
            cam = client.camera
            key = (cam.update_timestamp, int(gui_res.value), bool(gui_depth.value))
            if last.get(cid) == key:
                continue
            last[cid] = key
            W = int(gui_res.value)
            H = max(16, int(round(W / max(cam.aspect, 1e-3))))
            fy = H / 2 / np.tan(cam.fov / 2)
            K = torch.tensor([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
            m = np.eye(4)
            m[:3, :3] = quat_to_R(cam.wxyz)
            m[:3, 3] = cam.position
            t0 = time.time()
            near_route = float(np.min(np.linalg.norm(P - np.asarray(cam.position), axis=1))) < 120.0
            with lock, torch.no_grad():
                img, alpha, _ = G.render(splats, torch.linalg.inv(torch.tensor(m, dtype=torch.float32, device=dev)),
                                         K, W, H, sh, ck['bg'], mode='RGB+ED', aa=ck['params'].get('antialiased', False))
            depth = None
            if gui_depth.value and near_route:                # z-depth; empty pixels (sky / background) far away
                depth = torch.where(alpha[..., 0] > 0.5, img[..., 3], torch.full_like(img[..., 3], 1e4)).cpu().numpy()
            client.scene.set_background_image((img[..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8),
                                              format='jpeg', jpeg_quality=85, depth=depth)
            gui_info.content = f'{W}x{H} rendered in {1000 * (time.time() - t0):.0f} ms'
        time.sleep(0.01)


if __name__ == '__main__':
    main()
