#!/usr/bin/env python3
"""Environment check for the Final Tracking container.

    scripts/dev.sh gpu

1. torch sees the CUDA device (name, VRAM, compute capability) and a matmul runs on it.
2. torchvision NMS runs on CUDA (needed by the 2D detector).
3. Key package versions are printed for the report (systems / models / libraries with versions).
"""
import importlib
import time


def main():
    import torch
    import torchvision
    print('torch %s (CUDA %s), torchvision %s' % (torch.__version__, torch.version.cuda, torchvision.__version__))
    assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'
    dev = torch.device('cuda')
    prop = torch.cuda.get_device_properties(dev)
    print('device: %s, %.1f GB, sm_%d%d' % (prop.name, prop.total_memory / 2**30, prop.major, prop.minor))

    a = torch.randn(4096, 4096, device=dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    b = a @ a
    torch.cuda.synchronize()
    print('matmul 4096^2 on GPU: %.2f ms, finite=%s' % ((time.perf_counter() - t0) * 1e3, bool(torch.isfinite(b).all())))

    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=torch.float32, device=dev)
    keep = torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8, 0.7], device=dev), 0.5)
    print('torchvision.ops.nms on CUDA keep=%s' % keep.tolist())
    assert keep.tolist() == [0, 2]

    for name in ('numpy', 'scipy', 'pandas', 'cv2', 'ultralytics', 'transformers', 'timm', 'lap', 'filterpy'):
        mod = importlib.import_module(name)
        print('%-12s %s' % (name, getattr(mod, '__version__', '?')))
    print('OK')


if __name__ == '__main__':
    main()
