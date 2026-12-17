"""Single-frame inference for the two selected pipelines. No sequence cache reads."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from mot.dataset import ROOT
from mot.detect import Detector
from mot.vision import vision_kind


def signature(cfg):
    if (cfg.det_tag not in ('yolo11x_1440_tta', 'yolo11x_1440') or cfg.seg_tag != 'm2f_cs'
            or cfg.depth_tag not in ('moge2', 'dav2L_518') or cfg.scooter_depth_tag or cfg.lift.pro_classes
            or cfg.flow_tag not in ('', 'raft_l_truck08', 'raft_l') or vision_kind(cfg) or cfg.rider_memory):
        raise ValueError('No live front end for this recipe. Legacy cache mode is for diagnostics only.')
    if cfg.flow_tag and (cfg.depth_tag != 'dav2L_518' or
                         cfg.lift.truck_as_car != (.8 if cfg.flow_tag == 'raft_l_truck08' else 0.)):
        raise ValueError('Incompatible flow inputs')
    return [cfg.det_tag, cfg.depth_tag, cfg.seg_tag, cfg.flow_tag]


class LiveInputs:
    def __init__(self, cfg, run):
        self.signature = signature(cfg)
        import torch
        from transformers import Mask2FormerForUniversalSegmentation
        from scripts import cache_seg
        torch.manual_seed(0)
        cv2.setNumThreads(1)
        cv2.setRNGSeed(0)
        self.det = Detector()
        self.det.kw['augment'] = cfg.det_tag.endswith('_tta')
        if cfg.depth_tag == 'moge2':
            for sub in ('src/moge_repo', 'pylib/depthnew'):
                sys.path.append(str(ROOT / 'outputs/cache' / sub))
            from scripts.cache_depth_new import MoGe2
            self.depth = MoGe2()
        else:
            from mot.depth import DepthModel
            self.depth = DepthModel()
        self.segment = cache_seg.segment
        self.seg = Mask2FormerForUniversalSegmentation.from_pretrained(
            cache_seg.MODEL, revision=cache_seg.REVISION).cuda().eval()
        self.flow = None
        self.meta = dict(signature=self.signature, torch=torch.__version__, depth=self.depth.config,
                         detector=dict(self.det.config, weights_sha256=self.det.weights_sha256,
                                       augment=self.det.kw['augment']),
                         segmentation=dict(model=cache_seg.MODEL, revision=cache_seg.REVISION, scale=.5))
        if cfg.flow_tag:
            from scripts.cache_flow import Raft_Large_Weights, raft_large, estimate_flow
            from mot.lift import LiftParams
            weights = Raft_Large_Weights.C_T_SKHT_V2
            self.flow = raft_large(weights=weights).cuda().eval()
            self.estimate_flow = estimate_flow
            self.lp = LiftParams(truck_as_car=cfg.lift.truck_as_car)
            self.meta['flow'] = dict(weights=str(weights), url=weights.url, updates=20)
        self.output = run / 'features'
        self.output.mkdir()
        self.prev = self.last = None

    def read(self, fr):
        if fr.is_start:
            self.prev = self.last = None
        if not fr.duplicate or self.last is None:
            if hashlib.sha256(fr.image_path.read_bytes()).hexdigest() != fr.image_sha256:
                raise ValueError('Invalid image digest at ' + fr.id)
            im = cv2.imread(str(fr.image_path))
            raw = np.round(self.det(im), 2).astype(float)
            depth = self.depth(im, fr.calib.K) if self.signature[1] == 'moge2' else self.depth(im)
            labels = self.segment(self.seg, fr.image_path, .5)
            self.last = raw, depth, labels
            flow = None
            if self.flow is not None:
                if self.prev is not None:
                    flow = self.estimate_flow(self.flow, fr, im, self.prev, depth, raw, self.lp)
                self.prev = im, fr.camera_timestamp_ns
        else:
            raw, depth, labels = self.last
            flow = None
        np.savez(self.output / (fr.id + '.npz'), Id=fr.id, image=fr.image_sha256, raw=raw, depth=depth,
                 labels=labels, flow=json.dumps(flow))
        return raw, depth, labels, decode_flow(flow)


def decode_flow(flow):
    if flow is not None:
        return flow['dt'], np.asarray(flow['boxes'], dtype=float).reshape(-1, 8)


class ReplayInputs:
    """Research replay of a completed live run. Read only the currently requested packet."""
    def __init__(self, cfg, run):
        self.root = Path(run)
        info = json.loads((self.root / 'test_info.json').read_text())
        if info['status'] != 'done' or info.get('input_mode') != 'live':
            raise ValueError('Replay requires a completed live run')
        self.meta = info['models']
        if self.meta['signature'] != signature(cfg):
            raise ValueError('Mismatched front end')

    def read(self, fr):
        with np.load(self.root / 'features' / (fr.id + '.npz'), allow_pickle=False) as z:
            if str(z['Id']) != fr.id or str(z['image']) != fr.image_sha256:
                raise ValueError('Mismatched packet at ' + fr.id)
            return z['raw'], z['depth'], z['labels'], decode_flow(json.loads(str(z['flow'])))
