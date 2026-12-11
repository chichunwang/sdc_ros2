#!/usr/bin/env python3
"""Cache per-frame metric depth maps (independent per image -> online-safe)."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mot.dataset import DATASETS, iter_frames, sequences  # noqa: E402
from mot.depth import DEFAULT_MODEL, DepthModel, DepthProModel, cache_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--short-side', type=int, default=518)
    ap.add_argument('--seqs', nargs='*', default=None)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    pro = 'DepthPro' in a.model
    tag = a.tag or ('depthpro' if pro else 'dav2L_%d' % a.short_side)
    m = DepthProModel(a.model) if pro else DepthModel(a.model, a.short_side)
    for track, role in [('02', 'development'), ('02', 'test'), ('01', 'test')]:
        ds = DATASETS[track]
        for seq in sequences(ds, role):
            if a.seqs and seq not in a.seqs:
                continue
            out = cache_path(ROOT / 'outputs/cache', tag, seq)
            if out.exists():
                print('skip', out)
                continue
            ids, maps, fpred, t0 = [], [], [], time.time()
            for fr in iter_frames(ds, role, only_seq=[seq]):
                ids.append(fr.id)
                img = cv2.imread(str(fr.image_path))
                if pro:
                    dmap, f = m(img, fr.calib.K[0, 0])
                    maps.append(dmap)
                    fpred.append(f)
                else:
                    maps.append(m(img))
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, ids=np.array(ids), depth=np.stack(maps), meta=json.dumps(m.config),
                     focal_pred=np.array(fpred))
            print('%s %d frames %.1fs%s' % (seq, len(ids), time.time() - t0,
                                           ('  predicted fx median %.0f' % np.median(fpred)) if fpred else ''))


if __name__ == '__main__':
    main()
