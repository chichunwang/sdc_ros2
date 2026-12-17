"""Independent COCO pose estimates, never conditioned on a track or another image."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import torch
import torchvision
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mot.dataset import DATASETS, ROOT, iter_frames, per_image_results, sequences

SHA = 'fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926'


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zoom', action='store_true', help='Overlapping tiles along the horizon')
    zoom = parser.parse_args().zoom
    weights = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
    path = Path(torch.hub.get_dir()) / 'checkpoints' / Path(weights.url).name
    if not path.exists():
        weights.get_state_dict(check_hash=True, weights_only=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError('Unexpected pose checkpoint')
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    opts = dict(min_size=960, max_size=2160, box_score_thresh=.12)
    model = keypointrcnn_resnet50_fpn(weights=weights, **opts).cuda().eval()
    top, bottom = (336, 592) if zoom else (240, 928)
    tiles = [(0, 576), (432, 1008), (864, 1440)] if zoom else [(0, 1440)]
    meta = dict(model=str(weights), url=weights.url, weights_sha256=SHA, seed=0,
                torch=torch.__version__, torchvision=torchvision.__version__, crop_top=top, bottom=bottom, tiles=tiles,
                license='torchvision BSD-3-Clause, COCO dataset terms for pretrained weights', **opts)

    def tile(image, left, right):
        image = image[top:bottom, left:right]
        x = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        p = model([x.cuda().permute(2, 0, 1).float() / 255])[0]
        boxes = p['boxes'].cpu().numpy()
        boxes[:, ::2] += left
        boxes[:, 1::2] += top
        kp = p['keypoints'].cpu().numpy()
        kp[:, :, 0] += left
        kp[:, :, 1] += top
        kp[:, :, 2] = p['keypoints_scores'].cpu().numpy()
        return [dict(box=b.astype(float).round(2).tolist(), score=round(float(s), 5),
                     points=k.astype(float).round(3).tolist())
                for b, s, k in zip(boxes, p['scores'].cpu(), kp)
                if (left == 0 or (b[0]+b[2])/2 >= left+72)
                and (right == 1440 or (b[0]+b[2])/2 < right-72)]

    def infer(path, calib):
        image = cv2.imread(str(path))
        return [p for l, r in tiles for p in tile(image, l, r)]

    root = ROOT / 'outputs/cache' / ('rider_zoom' if zoom else 'rider_pose')
    root.mkdir(exist_ok=True)
    for track, role in [('02', 'development'), ('01', 'test')]:
        ds = DATASETS[track]
        for seq in sequences(ds, role):
            target = root / (seq + '.json')
            if target.exists():
                raise FileExistsError(target)
            rows = {}
            start = time.monotonic()
            for fr, people in per_image_results(iter_frames(ds, role, [seq]), infer):
                rows[fr.id] = dict(sha256=fr.image_sha256, people=people)
                if len(rows) % 100 == 0:
                    print(seq, len(rows), round(time.monotonic() - start, 2), flush=True)
            payload = dict(meta=dict(meta, seconds=time.monotonic() - start), frames=rows)
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(payload, allow_nan=False))
            tmp.rename(target)


if __name__ == '__main__':
    main()
