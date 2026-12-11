#!/usr/bin/env python3
"""Cache per-frame metric depth maps from newer monocular geometry models (each image independently -> online-safe).

  PYTHONPATH=outputs/cache/src/moge_repo:outputs/cache/pylib/depthnew \
      python scripts/cache_depth_new.py --model moge2 --seqs M02 S01 S02
  PYTHONPATH=outputs/cache/src/da3_repo/src:outputs/cache/pylib/depthnew \
      python scripts/cache_depth_new.py --model da3metric --seqs M02 S01 S02

Models (source checkouts under outputs/cache/src, commits recorded in each cache's meta):
  moge2     microsoft/moge-2-vitl (MoGe-2, metric point map). The horizontal FoV is given from the calibrated fx,
            so only the scale/shape is predicted. Depth = z of the point map (metres), mask not applied.
  da3metric depth-anything/DA3METRIC-LARGE (Depth Anything 3 metric). Metres = focal * output / 300 with focal the
            mean of fx, fy of the calibrated K, scaled to the network's processing resolution (README convention).
Output: outputs/cache/depth/<tag>/<seq>.npz with ids, depth (N x 464 x 720 float16), meta -- the same layout as
dav2L_518, so mot/lift.py reads it with depth_tag=<tag>. The absolute scale is still calibrated on Dev
(scripts/calibrate_lift.py --depth <tag>).
"""
import argparse
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames, sequences  # noqa: E402
from mot.depth import cache_path  # noqa: E402

OUT_HW = (464, 720)


def git_rev(path):
    try:
        return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except Exception:
        return ''


class MoGe2:
    name = 'microsoft/moge-2-vitl'
    flip = False

    def __init__(self, device='cuda'):
        import torch
        from moge.model.v2 import MoGeModel
        self.torch, self.device = torch, device
        self.model = MoGeModel.from_pretrained(self.name).to(device).eval()
        self.config = dict(model=self.name, src='outputs/cache/src/moge_repo',
                           commit=git_rev(ROOT / 'outputs/cache/src/moge_repo'), fov_from_K=True, apply_mask=False,
                           flip_tta=self.flip)

    def __call__(self, img_bgr, K):
        torch = self.torch
        h, w = img_bgr.shape[:2]
        fov_x = float(np.degrees(2 * np.arctan(w / (2 * K[0, 0]))))
        x = torch.from_numpy(np.ascontiguousarray(img_bgr[:, :, ::-1])).to(self.device).permute(2, 0, 1).float() / 255.0
        with torch.no_grad():
            out = self.model.infer(x, fov_x=fov_x, apply_mask=False, use_fp16=True)
            d = out['depth'].float()
            if self.flip:
                # mirrored image (principal point at the image centre: cx 720.0 of 1440), mirrored back; geometric mean
                df = self.model.infer(torch.flip(x, dims=[2]), fov_x=fov_x, apply_mask=False, use_fp16=True)['depth'].float()
                d = torch.sqrt(d.clamp(min=1e-3) * torch.flip(df, dims=[1]).clamp(min=1e-3))
        d = torch.nn.functional.interpolate(d[None, None], size=OUT_HW, mode='bilinear', align_corners=False)[0, 0]
        return d.cpu().numpy().astype(np.float16)


class DA3Metric:
    name = 'depth-anything/DA3METRIC-LARGE'

    def __init__(self, device='cuda'):
        import torch
        # the API module imports the export helpers (video / COLMAP / mesh writers: moviepy, pycolmap, trimesh) at import
        # time; inference without export_dir never calls them, so a placeholder module stands in for them
        stub = types.ModuleType('depth_anything_3.utils.export')
        stub.export = lambda *a, **k: None
        sys.modules['depth_anything_3.utils.export'] = stub
        # same for the multi-view pose alignment helper (needs the `evo` trajectory package); single images never align
        stub2 = types.ModuleType('depth_anything_3.utils.pose_align')
        stub2.align_poses_umeyama = lambda *a, **k: None
        sys.modules['depth_anything_3.utils.pose_align'] = stub2
        from depth_anything_3.api import DepthAnything3
        self.torch, self.device = torch, device
        self.model = DepthAnything3.from_pretrained(self.name).to(device=torch.device(device)).eval()
        self.config = dict(model=self.name, src='outputs/cache/src/da3_repo',
                           commit=git_rev(ROOT / 'outputs/cache/src/da3_repo'), process_res=504,
                           metric='focal_at_process_res * out / 300')

    def __call__(self, img_bgr, K):
        torch = self.torch
        rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
        with torch.no_grad():
            pred = self.model.inference([rgb], process_res=504)
        d = np.asarray(pred.depth[0], dtype=np.float32)
        f = 0.5 * (K[0, 0] + K[1, 1]) * d.shape[1] / img_bgr.shape[1]   # focal at the processing resolution
        d = torch.from_numpy(f * d / 300.0)
        d = torch.nn.functional.interpolate(d[None, None], size=OUT_HW, mode='bilinear', align_corners=False)[0, 0]
        return d.numpy().astype(np.float16)


class MoGe2Flip(MoGe2):
    """MoGe-2 with horizontal-flip test-time augmentation (geometric mean of the image and its mirror)."""
    flip = True


class MoGe3:
    """MoGe-3 ViT-L (microsoft/moge-3-vitl): the MoGe-2 estimate plus a sparse 3D refinement (FlexGEMM, Triton build)."""
    name = 'microsoft/moge-3-vitl'

    def __init__(self, device='cuda'):
        import torch
        from moge.model.v3 import MoGeModel
        self.torch, self.device = torch, device
        self.model = MoGeModel.from_pretrained(self.name).to(device).eval()
        self.config = dict(model=self.name, src='outputs/cache/src/moge_repo',
                           commit=git_rev(ROOT / 'outputs/cache/src/moge_repo'), fov_from_K=True, apply_mask=False,
                           refine_steps=3, flexgemm=git_rev(ROOT / 'outputs/cache/src/flexgemm_repo'))

    def __call__(self, img_bgr, K):
        torch = self.torch
        h, w = img_bgr.shape[:2]
        fov_x = float(np.degrees(2 * np.arctan(w / (2 * K[0, 0]))))
        x = torch.from_numpy(np.ascontiguousarray(img_bgr[:, :, ::-1])).to(self.device).permute(2, 0, 1).float() / 255.0
        with torch.no_grad():
            d = self.model.infer(x, fov_x=fov_x, apply_mask=False, use_fp16=True)['depth'].float()
        d = torch.nan_to_num(d, nan=0.0, posinf=0.0)
        d = torch.nn.functional.interpolate(d[None, None], size=OUT_HW, mode='bilinear', align_corners=False)[0, 0]
        return d.cpu().numpy().astype(np.float16)


MODELS = {'moge2': MoGe2, 'moge2flip': MoGe2Flip, 'moge3': MoGe3, 'da3metric': DA3Metric}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=sorted(MODELS), required=True)
    ap.add_argument('--seqs', nargs='*', default=None)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--limit', type=int, default=0, help='first N frames only (smoke test, writes to <tag>_smoke)')
    a = ap.parse_args()
    tag = (a.tag or a.model) + ('_smoke' if a.limit else '')
    m = MODELS[a.model]()
    for track, role in [('02', 'development'), ('02', 'test'), ('01', 'test')]:
        ds = DATASETS[track]
        for seq in sequences(ds, role):
            if a.seqs and seq not in a.seqs:
                continue
            out = cache_path(ROOT / 'outputs/cache', tag, seq)
            if out.exists():
                print('skip', out)
                continue
            ids, maps, t0 = [], [], time.time()
            for fr in iter_frames(ds, role, only_seq=[seq]):
                if a.limit and len(ids) >= a.limit:
                    break
                ids.append(fr.id)
                maps.append(m(cv2.imread(str(fr.image_path)), fr.calib.K))
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, ids=np.array(ids), depth=np.stack(maps), meta=json.dumps(m.config))
            dd = np.stack(maps).astype(np.float32)
            print('%s %d frames %.1fs  fx %.1f  depth p5/p50/p95 %.1f / %.1f / %.1f' % (
                seq, len(ids), time.time() - t0, fr.calib.K[0, 0], *np.percentile(dd, [5, 50, 95])))


if __name__ == '__main__':
    main()
