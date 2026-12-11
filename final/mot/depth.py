"""Per-frame monocular metric depth (Depth Anything V2 Metric, Hugging Face transformers).

Each image is processed independently, so cached depth maps are online-safe. Maps are stored at
half resolution (464 x 720) in float16; the absolute scale is calibrated later on the Dev set.
"""
from pathlib import Path

import numpy as np

DEFAULT_MODEL = 'depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf'


class DepthModel:
    def __init__(self, name=DEFAULT_MODEL, short_side=518, device='cuda'):
        import torch
        from transformers import AutoModelForDepthEstimation
        self.torch = torch
        self.model = AutoModelForDepthEstimation.from_pretrained(name).to(device).eval()
        self.device = device
        self.short_side = short_side
        self.config = dict(model=name, short_side=short_side)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, image_bgr, out_hw=(464, 720)):
        torch = self.torch
        h, w = image_bgr.shape[:2]
        s = self.short_side / min(h, w)
        th, tw = int(round(h * s / 14)) * 14, int(round(w * s / 14)) * 14
        x = torch.from_numpy(np.ascontiguousarray(image_bgr[:, :, ::-1])).to(self.device)
        x = x.permute(2, 0, 1)[None].float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(th, tw), mode='bicubic', align_corners=False)
        x = (x - self.mean) / self.std
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            d = self.model(pixel_values=x).predicted_depth
        d = torch.nn.functional.interpolate(d[:, None].float(), size=out_hw, mode='bilinear',
                                            align_corners=False)[0, 0]
        return d.cpu().numpy().astype(np.float16)


def cache_path(cache_root, tag, seq):
    return Path(cache_root) / 'depth' / tag / ('%s.npz' % seq)


class DepthProModel:
    """Apple Depth Pro (transformers >= 4.50; run with PYTHONPATH=outputs/cache/pylib/tf452).

    Depth Pro predicts metric depth together with its own field of view. Metric depth scales with the
    focal length, so the map is rescaled by f_known / f_predicted using the calibrated fx.
    """

    def __init__(self, name='apple/DepthPro-hf', device='cuda'):
        import torch
        from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast
        self.torch = torch
        self.proc = DepthProImageProcessorFast.from_pretrained(name)
        self.model = DepthProForDepthEstimation.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()
        self.device = device
        self.config = dict(model=name, focal_rescale=True)

    def __call__(self, image_bgr, fx, out_hw=(464, 720)):
        torch = self.torch
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        inp = self.proc(images=rgb, return_tensors='pt').to(self.device)
        with torch.no_grad():
            out = self.model(pixel_values=inp['pixel_values'].half())
        post = self.proc.post_process_depth_estimation(out, target_sizes=[image_bgr.shape[:2]])[0]
        d = post['predicted_depth'].float()
        f_pred = float(post['focal_length'])
        d = d * (fx / f_pred)
        d = torch.nn.functional.interpolate(d[None, None], size=out_hw, mode='bilinear', align_corners=False)[0, 0]
        return d.cpu().numpy().astype(np.float16), f_pred
