#!/usr/bin/env python3
"""Side-by-side top-down comparison of several runs from their diag_topdown.py outputs (host python, PIL only).

Each row: the run's 3DGS seen from 5/30/60/90 deg around the same road point + its 40 m bird's-eye view; last row:
the fused LoGeR cloud (from the first run's diag folder).

  python3 diag/compare_topdown.py <tag> <loc> <run>:<label> [<run>:<label> ...]
      e.g. loc = 2_frame00984 -> outputs/cache/diag/compare_topdown_<tag>_<loc>.jpg
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

D = Path(__file__).resolve().parents[1] / 'outputs' / 'cache' / 'diag'


def main():
    tag, loc = sys.argv[1], sys.argv[2]
    runs = [a.split(':', 1) for a in sys.argv[3:]]
    rows = []
    for r, name in runs:
        o = np.asarray(Image.open(D / f'topdown_{r}' / f'orbit_{loc}.jpg'))
        hh = o.shape[0] // 4
        b = np.asarray(Image.open(D / f'topdown_{r}' / f'birdseye_{loc}.jpg'))
        bt = b[:b.shape[0] // 2, :b.shape[1] // 3]
        bt = np.asarray(Image.fromarray(bt).resize((int(bt.shape[1] * hh / bt.shape[0]), hh)))
        im = Image.fromarray(np.concatenate([o[:hh], bt], 1))
        d = ImageDraw.Draw(im)
        d.rectangle([0, hh - 30, 360, hh], fill=(0, 0, 0))
        d.text((8, hh - 24), name, fill=(255, 255, 0))
        rows.append(np.asarray(im))
    c = np.asarray(Image.open(D / f'topdown_{runs[0][0]}' / f'orbit_{loc}.jpg'))
    crow = c[3 * (c.shape[0] // 4):]
    cb = np.asarray(Image.open(D / f'topdown_{runs[0][0]}' / f'birdseye_{loc}.jpg'))
    cbt = cb[cb.shape[0] // 2:, 2 * cb.shape[1] // 3:]
    hh = crow.shape[0]
    cbt = np.asarray(Image.fromarray(cbt).resize((int(cbt.shape[1] * hh / cbt.shape[0]), hh)))
    rows.append(np.concatenate([crow, cbt], 1))
    out = D / f'compare_topdown_{tag}_{loc}.jpg'
    Image.fromarray(np.concatenate(rows, 0)).save(out, quality=88)
    print(out)


if __name__ == '__main__':
    main()
