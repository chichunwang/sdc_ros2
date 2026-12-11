#!/usr/bin/env python3
"""Convert an X11 window dump (xwd, ZPixmap 24/32 bpp) to PNG, optionally downscaled.

Host:      xwd -root -silent > outputs/cache/shots/rviz.xwd      (or: xwd -name RViz ...)
Container: python scripts/t2/xwd2png.py outputs/cache/shots/rviz.xwd [--scale 0.5]
"""
import argparse
import struct
from pathlib import Path

import cv2
import numpy as np


def read_xwd(path):
    b = Path(path).read_bytes()
    h = struct.unpack('>25I', b[:100])
    hsize, ver, fmt, depth, w, hgt = h[0], h[1], h[2], h[3], h[4], h[5]
    byte_order, bpp, bpl, ncolors = h[7], h[11], h[12], h[19]
    if ver != 7 or fmt != 2 or bpp not in (24, 32):
        raise ValueError('unsupported xwd (version %d, format %d, %d bpp)' % (ver, fmt, bpp))
    off = hsize + 12 * ncolors
    raw = np.frombuffer(b[off:off + bpl * hgt], np.uint8).reshape(hgt, bpl)
    px = raw[:, :w * (bpp // 8)].reshape(hgt, w, bpp // 8)
    # LSBFirst (0): bytes are B, G, R, (X); MSBFirst (1): (X), R, G, B
    return px[:, :, :3].copy() if byte_order == 0 else px[:, :, -3:][:, :, ::-1].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('xwd')
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    im = read_xwd(a.xwd)
    if a.scale != 1.0:
        im = cv2.resize(im, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
    out = a.out or str(Path(a.xwd).with_suffix('.png'))
    cv2.imwrite(out, im)
    print(out, im.shape)


if __name__ == '__main__':
    main()
