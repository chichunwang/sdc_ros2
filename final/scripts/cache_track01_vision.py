#!/usr/bin/env python3
"""Cache independent Mask R-CNN predictions and frozen DINOv2 descriptors for Track01."""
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
from mot.dataset import DATASETS, iter_frames  # noqa: E402
from mot.detect import load_cache, sha256  # noqa: E402
from mot.lift import merge_classes  # noqa: E402
from mot.pipeline import variant  # noqa: E402

REV = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
MASK_SHA = '73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e'
DINO_SHA = 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
CACHE = ROOT / 'outputs/cache'


def load_model(kind):
    if kind == 'mask':
        from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
        weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        path = Path(torch.hub.get_dir()) / 'checkpoints' / weights.url.split('/')[-1]
        if not path.exists():
            weights.get_state_dict(check_hash=True, progress=False)
        if sha256(path) != MASK_SHA:
            raise ValueError('Mask R-CNN checkpoint hash mismatch')
        return maskrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=.25).cuda().eval()
    from huggingface_hub import snapshot_download
    from transformers import AutoModel
    path = Path(snapshot_download('facebook/dinov2-small', revision=REV,
                                  allow_patterns=['config.json', 'model.safetensors']))
    if sha256(path / 'model.safetensors') != DINO_SHA:
        raise ValueError('DINOv2 checkpoint hash mismatch')
    return AutoModel.from_pretrained(path, local_files_only=True).cuda().eval()


def masks(model, rgb):
    x = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float() / 255
    result = model([x])[0]
    # Torchvision uses the original COCO IDs, Ultralytics uses contiguous zero-based IDs.
    mapping = {1: 0, 2: 1, 3: 2, 4: 3, 6: 5, 8: 7}
    boxes, crops = [], []
    for k, label in enumerate(result['labels'].tolist()):
        if label not in mapping:
            continue
        box = result['boxes'][k].tolist()
        x1, y1, x2, y2 = np.rint(box).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        patch = result['masks'][k, 0, y1:y2, x1:x2] >= .5
        if not patch.numel():
            continue
        boxes.append([*box, result['scores'][k].item(), mapping[label]])
        crops.append(np.packbits(patch.cpu().numpy()))
    bits = np.concatenate(crops) if crops else np.empty(0, np.uint8)
    return dict(boxes=np.asarray(boxes, np.float32).reshape(-1, 6), bits=bits)


def describe(model, rgb, det, cfg):
    boxes, crops = [], []
    for _, _, box, _, _ in merge_classes(det, cfg.lift, rgb.shape[1]):
        x1, y1, x2, y2 = np.maximum(0, np.rint(box).astype(int))
        crop = rgb[y1:y2, x1:x2]
        if crop.size:
            crops.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR))
            boxes.append(box)
    emb = np.empty((0, 384), np.float16)
    if crops:
        x = torch.from_numpy(np.stack(crops)).cuda().float() / 255
        x = (x - x.new_tensor([.485, .456, .406])) / x.new_tensor([.229, .224, .225])
        cls = torch.cat([model(z).last_hidden_state[:, 0] for z in x.permute(0, 3, 1, 2).split(24)])
        emb = torch.nn.functional.normalize(cls).half().cpu().numpy()
    return dict(boxes=np.array(boxes, float).reshape(-1, 4), emb=emb)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='+', choices=['M02', 'S01', 'S02'], default=['M02', 'S01', 'S02'])
    ap.add_argument('--models', nargs='+', choices=['mask', 'dino'], default=['mask', 'dino'])
    ap.add_argument('--root', type=Path, default=CACHE / 'track01_vision')
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = variant('t1_10m')
    for kind in args.models:
        model = load_model(kind)
        for seq in args.seqs:
            track, role = ('02', 'development') if seq == 'M02' else ('01', 'test')
            folder = args.root / kind / seq
            folder.mkdir(parents=True, exist_ok=True)
            meta = dict(model=kind, sha256=MASK_SHA if kind == 'mask' else DINO_SHA, seq=seq)
            if kind == 'dino':
                path = CACHE / 'det' / cfg.det_tag / (seq + '.json')
                _, dets = load_cache(path)
                meta.update(revision=REV, det_sha256=sha256(path))
            target = folder / 'manifest.json'
            if target.exists():
                manifest = json.loads(target.read_text())
                if manifest['meta'] != meta:
                    raise ValueError('Stale cache: ' + str(target))
                if all(sha256(folder / (i + '.npz')) == h for i, h in manifest['files'].items()):
                    continue
                raise ValueError('Cache hash mismatch')
            files = {}
            start = time.monotonic()
            total = 0
            for fr in iter_frames(DATASETS[track], role, only_seq=[seq]):
                rgb = cv2.cvtColor(cv2.imread(str(fr.image_path)), cv2.COLOR_BGR2RGB)
                arrays = masks(model, rgb) if kind == 'mask' else describe(model, rgb, dets[fr.id], cfg)
                path = folder / (fr.id + '.npz')
                np.savez(path, image_sha=fr.image_sha256, **arrays)
                files[fr.id] = sha256(path)
                total += len(arrays['boxes'])
                if len(files) % 50 == 0 or len(files) == 1:
                    print(kind, fr.id, total, round(time.monotonic() - start, 2), flush=True)
            target.write_text(json.dumps(dict(meta=meta, files=files), indent=2))
            print('done', kind, seq, len(files), total, round(time.monotonic() - start, 2), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
