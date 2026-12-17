#!/usr/bin/env python3
"""Cache per-frame Cityscapes semantic maps (Mask2Former Swin-L), one image at a time (online-safe).

  python scripts/cache_seg.py [--seqs S01 S02] [--scale 0.5]

Output: outputs/cache/seg/m2f_cs/<seq>.npz with ids, labels (uint8, Cityscapes train ids 0..18, downscaled by
--scale with nearest neighbour) and meta. Used for the ground-contact class of each detection (road / sidewalk).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames, per_image_results, sequences  # noqa: E402

MODEL = 'facebook/mask2former-swin-large-cityscapes-semantic'
REVISION = '062c2c0cf95dd6080a50b56ffc1fe2ad2d63513e'
TAG = 'm2f_cs'
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def cache_path(seq):
    return ROOT / 'outputs/cache/seg' / TAG / ('%s.npz' % seq)


def segment(model, path, scale):
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    x = np.pad(x, ((0, ph), (0, pw), (0, 0)))
    t = torch.from_numpy(x).permute(2, 0, 1)[None].cuda()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        o = model(pixel_values=t)
    # semantic map = sum_q softmax(class)_q * sigmoid(mask)_q (the processor's post-processing)
    cls = o.class_queries_logits.float().softmax(-1)[..., :-1]           # (1, Q, C)
    msk = o.masks_queries_logits.float().sigmoid()                        # (1, Q, h, w)
    msk = torch.nn.functional.interpolate(msk, size=(H + ph, W + pw), mode='bilinear',
                                          align_corners=False)[..., :H, :W]
    seg = torch.einsum('bqc,bqhw->bchw', cls, msk).argmax(1)[0].byte().cpu().numpy()
    if scale != 1.0:
        seg = cv2.resize(seg, (int(round(W * scale)), int(round(H * scale))),
                         interpolation=cv2.INTER_NEAREST)
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='*', default=None)
    ap.add_argument('--scale', type=float, default=0.5)
    a = ap.parse_args()
    model = None
    for track, role in [('02', 'development'), ('02', 'test'), ('01', 'test')]:
        ds = DATASETS[track]
        for seq in sequences(ds, role):
            if a.seqs and seq not in a.seqs:
                continue
            out = cache_path(seq)
            if out.exists():
                print('skip', out)
                continue
            if model is None:
                from transformers import Mask2FormerForUniversalSegmentation
                model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL, revision=REVISION).cuda().eval()
            ids, maps, t0 = [], [], time.time()
            stream = iter_frames(ds, role, only_seq=[seq])
            for fr, seg in per_image_results(stream, lambda path, _: segment(model, path, a.scale)):
                ids.append(fr.id)
                maps.append(seg)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, ids=np.array(ids), labels=np.stack(maps),
                                meta=json.dumps(dict(model=MODEL, revision=REVISION, scale=a.scale)))
            print('%s %d frames %.1fs' % (seq, len(ids), time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
